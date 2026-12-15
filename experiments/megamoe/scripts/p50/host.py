"""A foreground agent for one eligible node, executed by the SSH coordinator."""

import contextlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path


DEVICES = [str(index) for index in range(8)]
NODE_PATTERN = r"lab(?:1|2|3|9|11|12)-[1235678]"
DEVICE_FILES = ["/dev/davinci" + index for index in DEVICES]


def read(*args):
    return subprocess.check_output(args, timeout=10, universal_newlines=True).strip()


def driver_reservations(raw):
    blocks = re.split(r"(?m)^udevid (?=\d+ )", raw)[1:]
    by_id = {block.split()[0]: block for block in blocks}
    if not set(DEVICES) <= set(by_id):
        raise RuntimeError("Incomplete /proc/uda/udevice inventory")
    return {index: [line.strip() for line in by_id[index].splitlines() if re.search(
        "has used by container|shared dev used by ns id", line)] for index in DEVICES}


def fuser_pids():
    if not all(Path(path).exists() for path in DEVICE_FILES):
        raise RuntimeError("Incomplete davinci device-file inventory")
    result = subprocess.run(["sudo", "-n", "fuser", *DEVICE_FILES], timeout=8, universal_newlines=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip():
        return []
    tokens = result.stdout.split()
    if result.returncode or not tokens or not all(token.isdigit() for token in tokens):
        raise RuntimeError("Unable to verify device-file occupancy: " + result.stderr.strip())
    return sorted({int(token) for token in tokens})


def snapshot():
    raw = read("npu-smi", "info")
    ok = sorted(set(re.findall(r"^\|\s*([0-7])\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|", raw, re.M)))
    idle = sorted(set(re.findall(r"No running processes found in NPU ([0-7])", raw)))
    process_rows = re.findall(r"^\|\s*([0-7])\s*\|\s*(\d+)\s*\|", raw, re.M)
    driver_file = "/proc/uda/udevice"
    reservations = driver_reservations(Path(driver_file).read_text() if os.access(driver_file, os.R_OK)
                                       else read("sudo", "-n", "cat", driver_file))
    return dict(ok=ok, idle=idle, npu_pids=sorted({int(pid) for _, pid in process_rows}),
                npu_processes={index: [int(pid) for device, pid in process_rows if device == index]
                               for index in DEVICES if any(device == index for device, _ in process_rows)},
                fuser_pids=fuser_pids(), reserved={index: lines for index, lines in reservations.items() if lines})


def free(state):
    return (state["ok"] == DEVICES and state["idle"] == DEVICES and not state["npu_pids"]
            and not state["fuser_pids"] and not state["reserved"])


def environment(a):
    root = Path(a["root"])
    # Every node independently verifies the same pinned runtime, EP data address and writable share.
    if not root.is_dir() or not os.access(str(root), os.W_OK | os.X_OK):
        raise RuntimeError("Benchmark share is not writable")
    mounts = read("findmnt", "-rn", "-T", str(root), "-o", "FSTYPE,SOURCE,TARGET").splitlines()
    shared = [mount for mount in mounts if mount.startswith(("nfs ", "nfs4 "))]
    if len(shared) != 1:
        raise RuntimeError("Benchmark root is not on the shared NFS mount")
    if read("docker", "image", "inspect", "--format", "{{.Id}}", a["image"]) != a["image"]:
        raise RuntimeError("Pinned runtime image unavailable")
    interface = read("ip", "-4", "-brief", "addr", "show", "dev", a["interface"])
    if not any(field.split("/")[0] == a["data_host"] for field in interface.split()):
        raise RuntimeError("Expected data-plane address is not present")
    return dict(uid=os.getuid(), gid=os.getgid(), mount=shared[0], data_host=a["data_host"])


def container(name, token):
    result = subprocess.run(["docker", "inspect", "--type", "container", "--format",
                             '{{.Id}} {{index .Config.Labels "ep32.p50"}} {{.State.Pid}}', name],
                            timeout=10, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode and re.search(r"No such (object|container)", result.stderr, re.I):
        return None
    fields = result.stdout.split()
    if (result.returncode or len(fields) != 3 or fields[1] != token
            or not re.fullmatch(r"[a-f0-9]{64}", fields[0]) or not fields[2].isdigit()):
        raise RuntimeError("Container ownership could not be verified: " + name)
    return fields[0], int(fields[2])


def stop_own(name, token):
    owned = container(name, token)
    if owned:
        result = subprocess.run(["docker", "rm", "-f", owned[0]], timeout=15, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True)
        if result.returncode and container(name, token) is not None:
            raise RuntimeError("Owned container removal failed: " + result.stderr.strip())


def identity(folder):
    fields = (folder / "stat").read_text().rsplit(")", 1)[1].split()
    return fields[19], fields[0]


def verify_holders(pids, cid, owned, proc=Path("/proc")):
    for pid in pids:
        folder = proc / str(pid)
        try:
            before, _ = identity(folder)
            member = cid in (folder / "cgroup").read_text()
            started, state = identity(folder)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if before == started and member:
            owned[pid] = started
        elif state not in ("Z", "X", "x") or owned.get(pid) != started or started != before:
            raise RuntimeError("External or unverified NPU PID {}; yielding".format(pid))


class UnverifiedReservation(RuntimeError):
    def __init__(self, message, *, pending=False):
        super().__init__(message)
        self.pending = pending


def driver_namespaces():
    path = Path("/proc/uda/namespace_node")
    if not path.exists():
        return {}
    try:
        raw = path.read_text() if os.access(path, os.R_OK) else read("sudo", "-n", "cat", str(path))
    except (OSError, subprocess.SubprocessError):
        return {}
    return {ns_id: int(pid) for ns_id, pid in re.findall(
        r"(?m)^ns_id\s+(\d+)\b[^\n]*?\broot_tgid\s+(\d+)\b", raw)}


def own_live_pid(pid, cid, proc):
    folder = proc / str(pid)
    try:
        started, state = identity(folder)
        member = cid in (folder / "cgroup").read_text()
        return member and state not in ("Z", "X", "x") and identity(folder)[0] == started
    except (OSError, IndexError, ValueError):
        return False


def verify_reservations(state, cid, init_pid, proc=Path("/proc")):
    if not state["reserved"]:
        return
    driver = driver_namespaces()
    namespaces = set()
    for resource in ("pid", "mnt", "user"):
        if init_pid:
            try:
                target = os.readlink("/proc/{}/ns/{}".format(init_pid, resource))
            except PermissionError:
                target = read("sudo", "-n", "readlink", "/proc/{}/ns/{}".format(init_pid, resource))
            except FileNotFoundError:
                continue
            namespaces.update(re.findall(r"\d+", target))
    pending = None
    for device, lines in state["reserved"].items():
        for line in lines:
            match = re.search(r"ns id\s*[=:]?\s*(\d+(?:\s+\d+)*)", line)
            ns_ids = match[1].split() if match else [None]
            container_id = re.search(r"container\s*[=:]?\s*([a-f0-9]{12,64})(?![a-f0-9])", line)
            for ns_id in ns_ids:
                if container_id:
                    known = cid.startswith(container_id[1])
                elif ns_id in driver:
                    # A mapped driver ID is stronger than a coincident Linux inode.
                    known = own_live_pid(driver[ns_id], cid, proc)
                elif ns_id and ns_id != "0":
                    known = ns_id in namespaces
                else:
                    known = any(own_live_pid(pid, cid, proc) for pid in state["npu_processes"].get(device, ()))
                if known:
                    continue
                message = "Unverified driver reservation on device {} (ns id {}, mapped {}); yielding".format(
                    device, ns_id, ns_id in driver)
                if line == "has used by container, ns id 0" and "0" not in driver:
                    pending = UnverifiedReservation(message, pending=True)
                else:
                    raise UnverifiedReservation(message)
    if pending:
        raise pending


@contextlib.contextmanager
def claim(root, node):
    import fcntl

    directory = Path(root) / ".p50-claims"
    directory.mkdir(exist_ok=True)
    with (directory / (node + ".lock")).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another P50 controller has already claimed " + node)
        yield


def control(timeout):
    if select.select([sys.stdin], [], [], timeout)[0]:
        request = sys.stdin.readline().strip()
        if request not in ("go", "pulse"):
            raise RuntimeError("Coordinator disconnected or cancelled")
        return request
    return None


def docker_args(a, name):
    run = a["run"]
    kind = a["kind"]
    payload = run + "/payload"
    phase = run + "/" + kind
    node = a["node"]
    return ["docker", "run", "--rm", "--name", name, "--label", "ep32.p50=" + a["token"],
            "--log-driver", "none", "--user", "{}:{}".format(os.getuid(), os.getgid()),
            "--group-add", "1000", "--group-add", str(a["group"]), "--tmpfs", "/tmp:rw,exec,size=16g",
            "-v", a["release"] + ":/job:ro", "-v", payload + ":/runbench:ro",
            "-v", phase + "/raw:/out", "-v", phase + "/job.json:/runbench-job.json:ro",
            "-v", payload + "/passwd-" + node + ":/etc/passwd:ro",
            "-v", payload + "/group-" + node + ":/etc/group:ro",
            "-v", "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro", "-e", "HOME=/tmp", "-e", "P50_NODE=" + node,
            "-e", "DEEPEP_MEGAMOE_FLEXBAL_PIPELINE=" + a["pipeline"],
            "-e", "DEEPEP_MEGAMOE_FLEXBAL_PLANNER=" + a["planner"],
            "-e", "DEEPEP_MEGAMOE_FLEXBAL_BWD_QP4=" + str(int(a["bwd_qp4"])),
            "-e", "DEEPEP_MEGAMOE_FLEXBAL_BWD_W1_MTE=" + str(int(a["bwd_w1_mte"])),
            "-e", "DEEPEP_MEGAMOE_FLEXBAL_DIAGNOSTIC=none", "--entrypoint", "/usr/bin/timeout"]


def cpu_action(a, name):
    args = docker_args(a, name) + ["--network", "none", "--cap-drop", "ALL", "--cpus", "2"]
    command = a["task"]
    if command in ("verify", "render"):
        args += ["-v", a["run"] + ":/results", "-v", a["reference"] + ":/reference:ro"]
    limit = {"probe": 120, "verify": 300, "render": 1800}[command]
    try:
        subprocess.run(args + [a["image"], "-k", "5", str(limit), "bash", "/runbench/launch.sh", a["kind"], command],
                       check=True, timeout=limit + 15)
    finally:
        stop_own(name, a["token"])


def run_stage(a, name):
    node, token = a["node"], a["token"]
    nodes = a["nodes"]
    ranks = a["data_hosts"]
    args = docker_args(a, name)
    for peer in nodes:
        args += ["--add-host", "ep32-{}:{}".format(peer, ranks[peer]),
                 "--add-host", "ep32-mapped-{}:::ffff:{}".format(peer, ranks[peer])]
    args += ["--privileged", "--network", "host", "--ipc", "host", "-v", "/dev:/dev",
             "-v", "/usr/local/dcmi:/usr/local/dcmi:ro", "-v", "/etc/hccn.conf:/etc/hccn.conf:ro",
             "-e", "RES_OPTIONS=timeout:1 attempts:1", "-e", "MASTER_ADDR=" + ranks[nodes[0]],
             "-e", "MASTER_PORT=" + str(a["port"]), "-e", "HCCL_IF_IP=" + ranks[node],
             "-e", "GLOO_SOCKET_IFNAME=" + a["interface"], "-e", "NODE_RANK=" + str(nodes.index(node)),
             a["image"], "-k", "8", "600", "bash", "/runbench/launch.sh", a["kind"], "run"]

    def interrupted(*_):
        raise RuntimeError("Coordinator interrupted")

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    with claim(a["root"], node):
        preflight = snapshot()
        print("PRE_READY", json.dumps(preflight), flush=True)
        if not free(preflight):
            raise RuntimeError("Busy before rendezvous")
        print("READY", flush=True)
        if control(35) != "go":
            raise RuntimeError("Missed release")
        preflight = snapshot()
        print("PRE_START", json.dumps(preflight), flush=True)
        if not free(preflight):
            raise RuntimeError("Late conflict or missed release")
        process = None
        # Raw training logs stay on the same mount as the binary traces.
        output = Path(a["run"]) / "logs" / (a["kind"] + "-worker-" + node + ".log")
        try:
            with output.open("xb") as log:
                process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            owned = {}
            start = last = time.monotonic()
            previous = None
            pending_reservation = None
            while process.poll() is None:
                if control(2) == "pulse":
                    last = time.monotonic()
                now = time.monotonic()
                if now - last > 25 or now - start > 610:
                    raise RuntimeError("Foreground/600-second run watchdog")
                state = snapshot()
                if state != previous:
                    print("ACTIVE_SNAPSHOT", json.dumps(state), flush=True)
                    previous = state
                if state["ok"] != DEVICES:
                    raise RuntimeError("Device health changed; yielding")
                pids = set(state["npu_pids"]) | set(state["fuser_pids"])
                if (pids or state["reserved"]) and process.poll() is None:
                    current = container(name, token)
                    if not current:
                        if process.poll() is not None:
                            break
                        raise RuntimeError("NPU activity before the owned container was identified; yielding")
                    verify_holders(pids, current[0], owned)
                    try:
                        verify_reservations(state, *current)
                    except UnverifiedReservation as error:
                        # One bounded recheck covers a split sample taken while the
                        # driver is creating its namespace. Never accept a bare
                        # ID 0 as ownership, and check all known PIDs every time.
                        if not error.pending or now - start >= 18:
                            raise
                        if pending_reservation is None:
                            pending_reservation = now
                        elif now - pending_reservation >= 4:
                            raise
                    else:
                        pending_reservation = None
                else:
                    pending_reservation = None
            if process.wait() != 0:
                raise RuntimeError("Benchmark container failed: {}".format(process.returncode))
        finally:
            stop_own(name, token)
            if process and process.poll() is None:
                process.wait(timeout=15)
        print("CLEAN_EXIT", flush=True)


def release(a, name):
    stop_own(name, a["token"])
    deadline = time.monotonic() + 60
    while True:
        state = snapshot()
        absent = container(name, a["token"]) is None
        if free(state) or state["ok"] != DEVICES or time.monotonic() >= deadline:
            print(json.dumps(dict(snapshot=state, container_removed=absent, released=absent and free(state))))
            return
        # The driver can take tens of seconds to clear a dead container's reservation.
        time.sleep(2)


def main(a):
    os.umask(0o002)
    cohort = a["nodes"]
    if (not re.fullmatch(NODE_PATTERN, a["node"]) or any(not re.fullmatch(NODE_PATTERN, node) for node in cohort)
            or (cohort and (len(set(cohort)) != 4 or a["node"] not in cohort
                            or len({node.rsplit("-", 1)[0] for node in cohort}) != 1))):
        raise RuntimeError("Node outside the eligible list")
    task = a["task"]
    if task == "status":
        print(json.dumps(dict(environment=environment(a), snapshot=snapshot())))
        return
    name = "ep32-p50-{}-{}-{}-{}".format(a["token"], a["kind"], a["node"], a.get("container_task", task))
    if task == "release":
        release(a, name)
        return
    environment(a)
    if task == "run":
        run_stage(a, name)
    elif task in ("probe", "verify", "render"):
        cpu_action(a, name)
    else:
        raise RuntimeError("Unknown host action")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
