"""Restrict listener allocation in a private Linux build of NCCL 2.32.7."""
import hashlib
from pathlib import Path
import sys

REV = "351f33fd087e0c4d0cfb99f1c61dc13da7996c28"
BEFORE = "7ad85944094bef6de9bd4cc552560f905df3029ea69edddef5205a1e563bebae"
LOW, HIGH = 50000, 50255


def insert_once(code, anchor, before):
    if code.count(anchor) != 1:
        raise ValueError("unexpected source layout")
    return code.replace(anchor, before + anchor)


def patch(raw):
    if hashlib.sha256(raw).hexdigest() != BEFORE:
        raise ValueError("unrecognized NCCL source")
    code = raw.decode()
    code = insert_once(code, "#include <mutex>", "#include <linux/in.h>\n#include <arpa/inet.h>\n")
    # All bootstrap and NET/IB listeners pass here. Do not shrink the outbound
    # ephemeral range or alter the host kernel defaults. Disable RAS separately.
    code = insert_once(code, "  // addr port should be 0 (Any port)", f"""
  const char* rankAddress = getenv("TF_RANK_IPV4");
  struct in_addr rankIp = {{}};
  if (!rankAddress || inet_pton(AF_INET, rankAddress, &rankIp) != 1 ||
      rankIp.s_addr == INADDR_ANY || sock->addr.sa.sa_family != AF_INET ||
      sock->addr.sin.sin_addr.s_addr != rankIp.s_addr) {{
    WARN("NCCL listener requires the explicit rank IPv4 address");
    return ncclInvalidArgument;
  }}
  constexpr uint32_t first = {LOW}, last = {HIGH};
  constexpr uint32_t range = first | (last << 16);
  SYSCHECK(setsockopt(sock->socketDescriptor, IPPROTO_IP, IP_LOCAL_PORT_RANGE, &range, sizeof(range)),
           "IP_LOCAL_PORT_RANGE");
""")
    return insert_once(code, "  SYSCHECK(listen(sock->socketDescriptor, 16384)", """
  const uint16_t assigned = ncclSocketToPort(&sock->addr);
  if (assigned < first || assigned > last || sock->addr.sin.sin_addr.s_addr != rankIp.s_addr) {
    WARN("NCCL listener outside the configured cable endpoint");
    return ncclInvalidArgument;
  }
""").encode()


if __name__ == "__main__":
    target = Path(sys.argv[1]) / "src/misc/socket.cc"
    if target.resolve() != target.absolute() or not target.is_file():
        raise SystemExit("invalid NCCL input")
    target.write_bytes(patch(target.read_bytes()))
