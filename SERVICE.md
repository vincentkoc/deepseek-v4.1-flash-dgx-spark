# Run the pair headless

Use the [verified runtime and rank data](RUNTIME.md). The service lives
through SSH logout. It is transient and ends on shutdown. It does not
enable boot startup, change global login settings, modify GPU clocks or
grant a worker access to the controller.

## Prepare each rank

Use the same recipe revision on the two hosts. Use private controller
storage for host-specific settings and receipts. Neither model weights
nor a repository checkout are needed on the controller at runtime.

For each host create a private JSON settings object with these fields.

| Field | Value |
| --- | --- |
| `host`, `rank` | Verified short hostname and integer 0 for the leader or 1 for the follower |
| `network` | Array of interface name, HCA name and numeric IPv4 RoCE v2 GID index |
| `seal` | The rank's [link identity](RUNTIME.md#prove-the-cable-before-copying-data) |
| `flags` | The identical JSON object emitted by [engine_config.py](engine_config.py) during AOT generation |
| `releases` | One entry each for `engine`, `collectives` and `assets` |

For each release include `sha256` and `bytes` from the archive receipt, and
`verified` set to the complete object returned by `release.py --verify`.
Use the checked packer's two-rank receipt as the second file.

For example, on each rank set `rank`, `interface`, `hca`, `gid` and `seal`
from the verified link. Set `private` to a mode 0700 directory outside
the checkout and `artifacts` to the directory with the three final build
receipts and engine configuration. Check the installed releases against
those receipts. Refuse any mismatch.

```bash
set -euo pipefail
set -C
umask 077
settings="$private/settings-$rank.json"
tables_receipt="$private/tables.json"
jq -en --arg host "$(hostname -s)" --argjson rank "$rank" \
    --arg interface "$interface" --arg hca "$hca" --argjson gid "$gid" --arg seal "$seal" \
    --slurpfile flags "$artifacts/engine.json" \
    --slurpfile engine "$artifacts/engine-build.json" \
    --slurpfile nccl "$artifacts/collectives-build.json" \
    --slurpfile assets "$artifacts/assets-build.json" '
    def release($r; $kind):
      if ($r | length) == 1 and $r[0].kind == $kind
      then $r[0] | {sha256, bytes, verified} else error("wrong release") end;
    {host:$host, rank:$rank, network:[$interface, $hca, $gid], seal:$seal,
     flags:$flags[0], releases:{
       engine:release($engine; "engine"), collectives:release($nccl; "collectives"),
       assets:release($assets; "assets")}}' >"$settings"
```

Keep these settings, the table receipt and the reviewed program digests
outside the checkout. Each rank gets its own host, rank and link identity.

[The local preparation command](rank_unit.py) rechecks the full model,
local tables, provenance and geometry. Run it as the service user.
Inspect the settings, code, generated command and digest before publishing.

```sh
python3 -I -B rank_unit.py "$settings" "$tables_receipt"
python3 -I -B rank_unit.py "$settings" "$tables_receipt" --publish "$reviewed_digest"
```

When the controller performs the checks separately, `render(plan)` accepts
the same settings plus `inputs` keyed by `model` and `tables-r0` or `tables-r1`.
Each contains the ordered manifest `files` and the exact `stamp` returned
by `weight_stamp` on that host before and after successful full verification.
Use `publish` only for the reviewed bytes on the matching host. Repeat the
hash checks if any file identity changes. A metadata stamp alone cannot
establish integrity. The [rank process](rank_runtime.py) checks all three
installed releases again at launch.

## Start and check

1. Verify the direct link, access policy and the two independent SSH routes.
   Check for concurrent jobs, GPU use and listeners. Each rank needs 110 GiB
   of available memory and more than 135 GiB free on the cache volume at
   launch. This free-space check also runs when prepared images exist.
   The unit must be absent. Record the two reviewed program digests.
2. Run the reviewed [transient service](https://manpages.ubuntu.com/manpages/noble/man1/systemd-run.1.html)
   commands from the previous step through the administrative route, first
   on the follower and then the leader. Only the fixed system service
   manager needs administrator privileges. Never run the rank program as
   root. Add a unique `--description` to the `systemd-run` options before
   the `--` separator. Record the description, invocation ID, main PID
   and exact program digest on each rank.
3. Check the two processes and the events for **these invocations**.
   The service has no effective capabilities and uses a private cache
   with read-only inputs. Only rank zero may bind the API, on IPv4
   loopback port 8888. The TCP plan listener on cable port 29578 can close
   after bootstrap. NCCL listeners must use the cable and its approved
   ports. Require the expected adapter, native IB and the two-rank RoCE
   messages in both journals. A running unit by itself is insufficient.
4. Confirm `/health` is ready and `/v1/models` lists the expected model.
   Test a real completion and a tool call before scoring. Verify that
   each rank opened its own Engram rows. Check memory headroom, active
   listeners and the original access routes again.
5. On a failed start or expiry of the 30-minute readiness budget, stop
   both units from **this activation**. Check description, invocation ID,
   UID, PID, control group and pinned argv against the receipt immediately
   before stopping. Stop the leader first and verify both transient units
   are gone. Leave unrelated services and any unknown owner untouched.

Useful commands on each host, after checking the expected identity.

```sh
unit=tf-deepseek-1214.service
systemctl show "$unit" -p InvocationID -p ActiveState -p SubState -p MainPID -p Description
journalctl --quiet --no-pager -o cat "_SYSTEMD_INVOCATION_ID=$invocation"
```

The supervisor samples available memory every 250 ms or faster. It stops
its own child immediately below 1 GiB, or after four continuous seconds
below 2 GiB. The engine's own memory floors still apply. A single rank
cannot serve the model. Investigate a guard stop before restarting either
side. Use the reviewed start procedure after a reboot.

## Use the API

Use the controller's verified SSH route to the leader.
Keep this foreground connection open while using the local OpenAI endpoint.

```sh
ssh -N -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o ForwardAgent=no \
    -L 127.0.0.1:18888:127.0.0.1:8888 "$leader"
```

In another terminal check the endpoint. The SSH forward binds only IPv4
loopback. A client on the leader itself uses port 8888 directly.

```sh
curl --noproxy '*' --fail --silent --show-error http://127.0.0.1:18888/v1/models
```

Only identities already permitted to use this forward can open the tunnel.
The API binds to loopback. Anyone with access to that local socket can
send a request. Stop the foreground SSH connection to close the forward.

```sh
curl --noproxy '*' --fail --silent --show-error http://127.0.0.1:18888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"Return only the sum of 17 and 25."}],"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32}'
```
