"""One cable, two ranks. Test native NCCL collectives without a control service."""
import ctypes as c
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

BLOCK = 32 << 20
REPEATS = 32
ID_BYTES = 128  # ncclUniqueId in the pinned nccl.h
LIBRARY_VERSION = 23207


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def cable(interface, hca, gid, seal):
    """Match hardware, GID and the sole addressed IPv4 link to the reviewed pair."""
    require(all(re.fullmatch(r"[a-zA-Z0-9_.-]{1,15}", x) and x not in (".", "..", "lo")
                for x in (interface, hca)) and 0 < gid <= 255, "link selector")
    network = Path("/sys/class/net") / interface
    port = Path("/sys/class/infiniband") / hca / "ports/1"
    require((network / "operstate").read_text().strip() == "up" and
            (port / "state").read_text().strip() == "4: ACTIVE", "link down")
    require((port / f"gid_attrs/ndevs/{gid}").read_text().strip() == interface and
            (port / f"gid_attrs/types/{gid}").read_text().strip() == "RoCE v2", "wrong GID")
    ip = ipaddress.IPv6Address((port / f"gids/{gid}").read_text().strip()).ipv4_mapped
    mac = (network / "address").read_text().strip()
    require(ip and hashlib.sha256(f"{ip}/{mac}".encode()).hexdigest() == seal, "link identity")
    raw = subprocess.check_output(["/usr/sbin/ip", "-j", "-4", "address", "show", "dev", interface],
                                  timeout=5, stderr=subprocess.DEVNULL)
    link, = json.loads(raw)
    addr, = link["addr_info"]
    require(addr["local"] == str(ip) and addr["prefixlen"] == 30, "link address")
    return str(ip), port


def environment(interface, hca, gid, local):
    return {
        "TF_RANK_IPV4": local,
        "NCCL_SOCKET_IFNAME": "=" + interface, "NCCL_SOCKET_FAMILY": "AF_INET",
        "NCCL_IB_HCA": f"={hca}:1", "NCCL_IB_GID_INDEX": str(gid),
        "NCCL_NET": "IB", "NCCL_NET_PLUGIN": "none", "NCCL_IB_DISABLE": "0",
        "NCCL_RAS_ENABLE": "0", "NCCL_OOB_NET_ENABLE": "0", "NCCL_CONF_FILE": "/dev/null",
        "NCCL_CUMEM_ENABLE": "0", "NCCL_CUMEM_HOST_ENABLE": "0",
        "NCCL_MAX_NCHANNELS": "4", "NCCL_PROTO": "Simple", "NCCL_BUFFSIZE": "2097152",
    }


class UniqueId(c.Structure):
    _fields_ = [("data", c.c_ubyte * ID_BYTES)]


class DeviceError(Exception):
    def __init__(self, function, code):
        super().__init__(function, code)
        self.function = function
        self.code = code


def bind(lib, name, *types):
    call = getattr(lib, name)
    call.argtypes, call.restype = types, c.c_int

    def checked(*args):
        result = call(*args)
        if result:
            raise DeviceError(name, result)

    return checked


class Pair:
    """Use a single in-place GPU buffer. The caller owns the private ID pipe."""

    def __init__(self, library, rank):
        require(rank in (0, 1), "rank")
        self.rank = rank
        self.comm, self.buffer = c.c_void_p(), c.c_void_p()
        self.host = bytearray(BLOCK)
        self.host_ptr = (c.c_ubyte * BLOCK).from_buffer(self.host)
        cuda, nccl = c.CDLL("libcudart.so.13"), c.CDLL(str(library))
        ptr, integer, size = c.c_void_p, c.c_int, c.c_size_t
        value = integer()
        bind(nccl, "ncclGetVersion", c.POINTER(integer))(c.byref(value))
        require(value.value == LIBRARY_VERSION, "NCCL version")
        bind(cuda, "cudaGetDeviceCount", c.POINTER(integer))(c.byref(value))
        require(value.value == 1, "expected one GPU")
        bind(cuda, "cudaSetDevice", integer)(0)
        attr = bind(cuda, "cudaDeviceGetAttribute", c.POINTER(integer), integer, integer)
        for index, expected in ((75, 12), (76, 1)):
            attr(c.byref(value), index, 0)
            require(value.value == expected, "expected SM121")
        self.get_id = bind(nccl, "ncclGetUniqueId", c.POINTER(UniqueId))
        self.connect = bind(nccl, "ncclCommInitRank", c.POINTER(ptr), integer, UniqueId, integer)
        self.copy = bind(cuda, "cudaMemcpy", ptr, ptr, size, integer)
        self.sync = bind(cuda, "cudaDeviceSynchronize")
        self.broadcast = bind(nccl, "ncclBroadcast", ptr, ptr, size, integer, integer, ptr, ptr)
        self.reduce = bind(nccl, "ncclAllReduce", ptr, ptr, size, integer, integer, ptr, ptr)
        self.destroy = bind(nccl, "ncclCommDestroy", ptr)
        self.abort = bind(nccl, "ncclCommAbort", ptr)
        self.free = bind(cuda, "cudaFree", ptr)
        bind(cuda, "cudaMalloc", c.POINTER(ptr), size)(c.byref(self.buffer), BLOCK)

    def join(self, reader, writer):
        identity = UniqueId()
        if self.rank == 0:
            self.get_id(c.byref(identity))
            writer.write(b"I" + bytes(identity))
            writer.flush()
        else:
            data = reader.read(ID_BYTES)
            require(len(data) == ID_BYTES, "incomplete communicator")
            identity = UniqueId.from_buffer_copy(data)
        self.connect(c.byref(self.comm), 2, identity, self.rank)

    def send(self, count):
        require(0 < count <= BLOCK, "block size")
        if self.rank == 0:
            self.copy(self.buffer, self.host_ptr, count, 1)
        self.broadcast(self.buffer, self.buffer, count, 1, 0, self.comm, None)
        self.sync()
        if self.rank == 1:
            self.copy(self.host_ptr, self.buffer, count, 2)

    def benchmark(self, port):
        # uint8 sum across distinct ranks checks both directions, including tails.
        self.host[:] = bytes([self.rank + 1]) * BLOCK
        self.copy(self.buffer, self.host_ptr, BLOCK, 1)
        self.reduce(self.buffer, self.buffer, BLOCK, 1, 0, self.comm, None)
        self.sync()
        self.copy(self.host_ptr, self.buffer, BLOCK, 2)
        require(self.host == b"\x03" * BLOCK, "all-reduce mismatch")
        counter = port / "counters" / ("port_rcv_data" if self.rank else "port_xmit_data")
        before = int(counter.read_text())
        start = time.monotonic_ns()
        for _ in range(REPEATS):
            self.broadcast(self.buffer, self.buffer, BLOCK, 1, 0, self.comm, None)
        self.sync()
        elapsed = time.monotonic_ns() - start
        # A nonuniform final transfer has to cross the bus and survive both copies.
        check = bytes(range(251)) * ((BLOCK - 1) // 251)
        self.host[:len(check)] = check if self.rank == 0 else bytes(len(check))
        self.send(len(check))
        require(self.host[:len(check)] == check, "broadcast mismatch")
        return {"bytes": BLOCK * REPEATS, "nanoseconds": elapsed,
                "counter_words": int(counter.read_text()) - before}

    def close(self, failed):
        try:
            if self.comm:
                (self.abort if failed else self.destroy)(self.comm)
        finally:
            if self.buffer:
                self.free(self.buffer)


def listener_addresses(pid):
    """Read only the given process's TCP listeners in our network namespace."""
    owned = set()
    for entry in Path(f"/proc/{pid}/fd").iterdir():
        try:
            link = os.readlink(entry)
        except FileNotFoundError:
            continue
        match = re.fullmatch(r"socket:\[(\d+)\]", link)
        if match:
            owned.add(match[1])
    for proto in ("tcp", "tcp6"):
        for line in Path("/proc/self/net", proto).read_text().splitlines()[1:]:
            row = line.split()
            if row[3] != "0A" or row[9] not in owned:
                continue
            address, port = row[1].split(":")
            require(proto == "tcp", "unexpected listener family")
            yield socket.inet_ntoa(bytes.fromhex(address)[::-1]), int(port, 16)


def listeners(local):
    count = 0
    for address, port in listener_addresses(os.getpid()):
        require(address == local and 50000 <= port <= 50255, "other listener")
        count += 1
    return count


def transport_proof(log, hca):
    """Require the native IB backend and its expected adapter in the NCCL log."""
    data = os.pread(log.fileno(), 2 << 20, 0)
    flags = {
        "network": b"Using network IB" in data,
        "adapter": any(b"NET/IB : Using" in row and (hca + ":1").encode() in row
                       for row in data.splitlines()),
        "fallback": b"Using network Socket" in data,
    }
    return flags


def exchange(rank, library, interface, hca, gid, seal, work=None):
    """Run under separate SSH pipes. Only the controller sees the transient NCCL ID."""
    import resource
    import sys

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    reader = sys.stdin.buffer
    with os.fdopen(os.dup(1), "wb") as writer, os.fdopen(os.memfd_create("nccl-log"), "w+b") as log:
        # Keep library diagnostics away from the private binary protocol.
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)

        def report(tag, value):
            writer.write(tag + json.dumps(value, separators=(",", ":")).encode() + b"\n")
            writer.flush()

        stage = "cable"
        pair = None
        try:
            local, port = cable(interface, hca, gid, seal)
            require(not os.path.lexists("/etc/nccl.conf") and
                    not any(k.startswith("NCCL_") for k in os.environ), "external NCCL configuration")
            os.environ.update(environment(interface, hca, gid, local))
            os.environ.update({"CUDA_VISIBLE_DEVICES": "0", "CUDA_CACHE_DISABLE": "1",
                               "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET",
                               "NCCL_DEBUG_FILE": f"/proc/self/fd/{log.fileno()}"})
            stage = "cuda"
            pair = Pair(library, rank)
            try:
                stage = "join"
                pair.join(reader, writer)
                stage = "probe"
                result = pair.benchmark(port)
                result["listeners"] = listeners(local)
                proof = transport_proof(log, hca)
                stage = "provider"
                require(proof == {"network": True, "adapter": True, "fallback": False}, "transport")
                require(result["counter_words"] > 0 and result["nanoseconds"] > 0, "counter")
                if work is not None:
                    stage = "transfer"
                    result.update(work(pair))
            except BaseException:
                pair.close(True)
                raise
            stage = "close"
            pair.close(False)
            report(b"R", {"rank": rank, "transport": "IB", **result})
        except Exception as err:
            status = {"rank": rank, "stage": stage, "error": type(err).__name__,
                      "proof": transport_proof(log, hca)}
            if isinstance(err, DeviceError):
                status.update(function=err.function, code=err.code)
            report(b"E", status)
            raise SystemExit(1) from None
