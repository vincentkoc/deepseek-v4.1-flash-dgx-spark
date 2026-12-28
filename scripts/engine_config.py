"""Render identical, checked TensorFold flags for AOT and both ranks."""
import hashlib
import re
import shutil
import subprocess

CONFIG_SHA = "2b54fe3f3b305256a5991900446b01f88eb47ad25f7b67fca8df7e8182b2b201"
# A conservative text baseline. Change this in a new profile before rebuilding assets.
SETTINGS = {
    "CONTEXT": "131072", "POOL_TOKENS": "262144", "PARALLEL": "2",
    "EXPERT_TOPP": "", "DRAFTS": "1", "COPY_DRAFTER": "1", "COPY_FIRST": "1",
    "PREDICTION": "1", "VISION": "0", "SESSIONS": "0", "SESSION_DISK": "0",
    "SPARK_ATTIC": "0", "PREPARED_ONLY": "0", "NCCL_RAILS": "1",
}


def render(raw, *, prefill_4k=False):
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError("unexpected Mia configuration")
    # Only the pinned settings and dsv41_engine_env definition. Never source
    # a user's local.sh, .env, launch, worker or image-building helpers.
    lines = raw.decode().splitlines()
    source = "\n".join(lines[32:82] + lines[91:658])
    source += '\ndsv41_engine_env flags || exit 1\nprintf "%s\\n" "${flags[@]}"\n'
    bash = shutil.which("bash")
    if not bash:
        raise RuntimeError("Bash 4.3+ required")
    settings = dict(SETTINGS)
    if prefill_4k:
        settings.update(PF_4K="1", PF_WS_SHARE="1", GM_GU2="1")
    result = subprocess.run(
        [bash, "--norc", "--noprofile", "-c", source], check=True, text=True,
        stdin=subprocess.DEVNULL, capture_output=True,
        env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LC_ALL": "C",
             "IMAGE": "offline", **settings},
    )
    if result.stderr:
        raise RuntimeError("Mia configuration diagnostics")
    flags = {}
    for line in result.stdout.splitlines():
        if (line not in {"TENSORFOLD_TOOL_GRAMMAR=0", "HF_HUB_OFFLINE=1"}
                and not re.fullmatch(r"(?:TF_|NCCL_|MALLOC_)[A-Z0-9_]+=[A-Za-z0-9.,_:/+-]*", line)):
            raise ValueError("unexpected flag shape")
        name, value = line.split("=", 1)
        if name in flags and flags[name] != value:
            raise ValueError(f"conflicting settings for {name}")
        flags[name] = value
    if any(name.endswith("EXPERT_TOPP") for name in flags):
        raise ValueError("baseline must retain full routing")
    for name in ("CONTEXT", "POOL_TOKENS", "DRAFTS", "PREDICTION", "COPY_DRAFTER"):
        if flags.get("TF_DSV41_" + name) != SETTINGS[name]:
            raise ValueError(f"missing setting {name}")
    if flags.get("TF_TP_WORLD") != "2" or flags.get("TF_COMM_BACKEND") != "roce":
        raise ValueError("unexpected topology")
    expected = {"GM_V2": "1", "PREFILL": "replay", "PREFILL_PIECES": "1", "PREFILL_DECODE_ROWS": "512"}
    for name in ("PF_4K", "PF_4K_MEMORY_OK", "PF_WS_SHARE", "GM_GU2"):
        expected[name] = "1" if prefill_4k else None
    if any(flags.get("TF_DSV41_" + k) != v for k, v in expected.items()):
        raise ValueError("unexpected prefill configuration")
    return flags
