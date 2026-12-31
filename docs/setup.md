# Set up the pair

## Before the first run

- Use two Linux arm64 DGX Sparks with CUDA 13, NVIDIA drivers, RDMA
  support, Python 3.11+ and systemd. The recipe uses the first user
  (UID and GID 1000), a home directory on the root NVMe volume and a
  filesystem that supports unnamed temporary files.
- Give that account journal access and permission to run `systemd-run`
  and `systemctl stop` through sudo. Start and stop from a terminal if
  sudo prompts. The model runs as the regular user.
- Install Docker, Git, curl and Bash 4.3+ on the leader. The account needs
  access to Docker and the pinned NVIDIA image. The build containers run
  without a network after the inputs have downloaded.
- Connect both Sparks to the controller independently. Confirm the host
  keys and test each alias with `ssh spark-a hostname` and
  `ssh spark-b hostname`. Substitute your aliases throughout.
  No SSH key or agent forwarding between Sparks is required.

## Direct link

Use one direct ConnectX cable. Assign the two usable IPv4 addresses in the
same private /30 subnet to its ends. Match the MTU on both ends. We used
1500. Verify RoCE v2, the GPU driver and the link on each Spark.

```sh
nvidia-smi
rdma link show
ip -br -4 address
cat /proc/sys/net/ipv4/ip_local_port_range
```

The controller expects matching interface names, HCA names and IPv4 GID
indices on both hosts. If several links qualify, set `interface` in
`local.toml`. Keep the following TCP traffic on the cable between those
two addresses only.

| Direction | Ports | Use |
| --- | --- | --- |
| Follower to leader | 29578 | TensorFold startup, plans and failure detection |
| Both directions | 50000–50255 | NCCL listeners |

The [NCCL patch](../scripts/nccl_ports.py) needs the entire listener range
inside the host's ephemeral port range. Use a recent Linux kernel with
per-socket port range support. Keep `/etc/nccl.conf` absent so the selected
settings take effect. The scripts leave network policy and drivers alone.

## Prepare once

Run the [quick start](../README.md#quick-start) from one checkout.
`--check` checks access, the direct link, memory, disk and build tools.
The full prepare also runs an NCCL transfer test. It checks the
[model hashes](../scripts/weights.lock.json), stages the
[pinned sources](../scripts/runtime.lock.json), builds the runtime, copies
the weights and packs and verifies the per-rank tables. Re-running prepare
rechecks existing files. Stop the service first.

Fresh builds use a [faster CPU planner](results.md#cpu-planning-time).
It builds the kernel list once per rank. The build compiles the server
before applying the patch. Existing profiles reuse their verified archives
and skip planning. There’s no need to rebuild a working pair.

Keep `local.toml` and the private `.spark/` directory together on the
controller. The latter tracks the pair and the specific launch it owns.
Each Spark keeps the model, release archives, generated rank program,
rank key and caches under `$HOME/models/deepseek-1214`. Retain the archives
for startup verification. The controller provisions one shared rank key
when both copies are absent. It refuses a half-provisioned pair.

### Copying runtime archives

The follower checks the size and SHA-256 of each saved archive against
the leader’s build record. If a copy differs, preparation stops. Otherwise
the follower requests only the missing files. The controller uses one SSH
session to check the follower and opens one to the leader only if needed.
Both Sparks still verify the runtime before installation.

We tested the [relay](../scripts/spark.py) with three binary files totaling
8 MiB. The [previous controller](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/0b87ee987cc37e6ec9f556ae8e7989fbf30be488/scripts/spark.py#L168-L170)
opened six sessions and sent all 8 MiB in every case.

| Already on the follower | Sessions | Archive bytes sent |
| --- | ---: | ---: |
| Nothing | 2 | 8,388,608 |
| Engine and NCCL | 2 | 4,194,306 |
| Engine, NCCL and compiled assets | 1 | 0 |

We substituted local processes for SSH on macOS and Linux ARM64.
Each platform ran three blocks in old, new, new, old order for each case,
after one warmup per version. All 72 measured transfers passed the file
checks. The counts cover only this step. They exclude the recipe messages,
model weights and Engram tables. The [relay tests](../tests/test_spark.py)
also cover interrupted transfers and corrupt cached files.

### Final checks on both Sparks

After the last copy, each Spark reads about 293 GiB from its own drive.
The [controller](../scripts/spark.py) now starts the two checks together.
Each Spark still verifies the full model, [its two Engram files](#checking-the-engram-tables)
and its compiled assets. The controller checks both replies and SSH exit
codes before it creates a shared key or replaces `.spark/pair.json`.
This step has a two-hour limit. If either check fails, the other Spark
may already have installed its launcher. The previous pair record stays
in place. Fix the reported problem and rerun `./prepare.sh` with the same
profile.

We timed two local workers on an ARM64 Mac with warm filesystem caches.
Each worker verified four synthetic model files and two Engram tables,
about 192 MiB per worker. The timer included starting Python, sending
the recipes over local pipes and saving the pair record. We simulated
the earlier build and transfers, asset checks and launcher installation.

| Python | Runs per method | Serial median | Parallel median | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 3.14.8 | 24 | 394.1 ms | 200.8 ms | 49.0% |
| 3.12.13 | 12 | 441.0 ms | 253.8 ms | 42.4% |

We warmed up each version once, then ran serial, parallel, parallel,
serial in each block. The parallel version had a lower mean time in all 18 blocks.
Within each test the saved record matched byte for byte. The file checks
overlapped in 24 of 24 parallel runs on Python 3.14 and 10 of 12 on 3.12.
Startup accounts for much of this small test. Full-size Spark timing
will depend on each drive’s read speed.

### Checking the Engram inputs

Before packing or reusing the tables, the leader [checks the sizes](../scripts/pack_tables.py)
of all five source files. Two threads compute the SHA-256 hashes so the
leader can read both 101.5 GB shards at once. A wrong size or digest stops
preparation before the packer runs.

We timed this check on an ARM64 Mac and in a Linux ARM64 VM on the same
machine. We used the five locked file names with synthetic contents,
two 128 MiB shards and the original sizes for the three smaller files.
The timer started at entry to `pack_tables` and stopped just before the
first existing table directory was checked. Times are medians and ranges.

| System | One reader | Two readers | Less time |
| --- | ---: | ---: | ---: |
| Linux, Python 3.11.2, two CPUs, tmpfs | 97.36 ms (95.33–105.38) | 52.06 ms (50.28–55.93) | 46.5% |
| macOS, Python 3.14.8, warm file cache | 92.94 ms (92.08–105.36) | 50.60 ms (50.11–56.53) | 45.6% |

After one warmup per version, we alternated ABBA and BAAB for 12 blocks
per system, with A using one reader. All 96 timed checks hashed the same
275,910,145 bytes and matched all five digests. The two shard reads
overlapped in all 48 parallel checks. One Linux harness setup error was
fixed before warmup. There were no timed errors or retries.

These files fit in memory. The check used nearly two CPU cores with
both readers active. The full 203 GB check on a Spark also depends on
NVMe bandwidth. Packing and inference were outside the timer.

### Checking the Engram tables

Each Spark verifies its local files. The [checker](../scripts/check_rank.py)
validates the row ranges for layers 1 and 14 before reading either table.
It hashes the two files in parallel and checks each header and SHA-256
against the expected layout and manifest. A failure on either layer stops
preparation. Repeated runs still read both files in full.

We timed [the directory check](../scripts/pack_tables.py) on an ARM64 Mac
with Python 3.15.1. Two synthetic tables had 196,608 rows each, 99 MiB
combined with warm filesystem caches. We alternated one and two threads in
12 ABBA blocks after one warmup each. All 48 checks returned identical
file names, sizes and hashes with zero errors.

| Table reads | Median | Range |
| --- | ---: | ---: |
| One at a time | 71.36 ms | 57.36–77.09 ms |
| Both at once | 37.56 ms | 31.37–41.33 ms |

The 47.4% reduction covers this local check alone. Full-size Spark
verification depends on NVMe bandwidth. Inference uses a separate reader.

## Startup checks

Before launching either rank, the controller checks each Spark and
compares its installed launcher’s SHA-256 with the saved digest. Each
Spark hashes the file during the host check and again just before
execution. In local tests this took two SSH sessions for preflight,
down from [four](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/6643cbeafd50471d017aa3e0501bccbca31ee804/scripts/spark.py#L300-L310).
Changing either launcher blocked both starts.

The controller sends each rank a compressed Python worker. Status and
benchmark checks need three files on the follower. The leader also
receives the API client. Build scripts travel only during the leader build.

| Input for both Sparks | [Previous worker](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/2d159b93bb3e0349582ac1b674ba3e39d1cf5e0d/scripts/spark.py#L98-L107) | [Per-command worker](../scripts/spark.py) | Reduction |
| --- | ---: | ---: | ---: |
| Startup preflight | 89,945 B | 38,714 B | 57.0% |
| `./start.sh status` | 92,997 B | 24,219 B | 74.0% |
| `./start.sh bench --repeat 6` | 93,008 B | 24,231 B | 73.9% |

We added the lengths of both [recipe packets](../tests/test_spark.py),
including the four-byte headers. Both versions used compression level 3,
the test hostnames, an empty interface and the test launcher digests.
These local counts exclude SSH overhead and replies. They measure bytes
sent to start the workers. A following release archive travels unchanged.
In an [earlier test](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/2d159b93bb3e0349582ac1b674ba3e39d1cf5e0d/docs/setup.md#startup-checks),
compression alone cut preflight input from 265,871 to 88,732 bytes (66.6%).

While the model loads, the controller opens one read-only SSH session per
Spark. Every ten seconds it checks both service invocations. The leader
also checks the local API. Once the model is ready and idle, both sessions
return evidence of native RoCE from the current launch and close before
the first prompt. The controller has a 30-minute limit. A broken connection
ends the check. Use `./start.sh status` to inspect the pair.

The controller [times startup](results.md#headless-restart) from the moment
it confirms the follower is running until the leader answers `17 + 25`
with `42`. This includes the leader launch, readiness checks, SSH and the
warmup request. It excludes preflight and the final checks. The time
appears only after both ranks confirm local Engram reads.

The leader now returns its journal check over the same SSH session as the
warmup answer. It waits for the controller to acknowledge the answer first.
The follower still gets a separate check. In local tests, this step took
two sessions, down from [three](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/184e768ec11f43dc4f5541febcc0d0c948b9423b/scripts/spark.py#L387-L392),
both with immediate readiness and after 20 pending polls. The leader has
145 seconds to answer and finish its check.

In a [local test](../tests/test_spark.py), the API reported 20 pending
checks and then readiness. The [previous loop](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/0fa0d712100b76e90bca7d0ac95952f28937be15/scripts/spark.py#L260-L274)
requested 21 health checks and 42 rank checks over 63 separate SSH sessions.
The [current loop](../scripts/spark.py) handled the same sequence with two.
The test uses local processes in place of SSH and simulated API responses.
It counts session starts during this step only. Model load time, SSH
authentication and token throughput were outside the test.

## Check a running pair

Run `./start.sh status` from the checkout that started the model. It uses
one SSH session per Spark. After the controller checks both services and
their logs, it asks for API health over the leader’s open session. In a
local test this took two sessions, down from
[three](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/228331f7befab0a68ce03f05616b08f27fc5592b/scripts/spark.py#L368-L374).

- **API ready, idle** means the model matched, the API reported zero
  connections and zero waiting requests, and it reported no failure.
- **API ready, idle unconfirmed** means the model is available but the
  [idle check](../scripts/client.py) did not pass. Let pending work finish
  and check again before benchmarking.
- **API warming or unavailable** means the leader has yet to report readiness.

Two established TCP connections on port 29578 can be normal on an idle
pair. TensorFold [opens them at startup](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/bootstrap.zig#L36-L53)
and [keeps them for plans and failure detection](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/fabric/tp/tp.zig#L84-L95).
Check the owning processes and both cable addresses before attributing
those connections to the pair.

## Stop an idle pair

Run `./stop.sh` from the checkout that started the pair. The controller
checks both services, asks the leader to confirm its identity again and
checks for active and waiting requests. Both counts must be zero, and
both connections must close successfully before the controller stops
the leader. It then rechecks the follower, stops it and confirms that
both services are gone. If only the follower started,
the same command can stop it without a working API on the leader.

For two running, idle ranks this took **seven SSH sessions**, down from
[nine](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/ba89411e2c63880037c0c768b38ed1c515eece9c/scripts/spark.py#L266-L284).
The leader’s second check and API request share its first connection.
Each privileged stop still has a separate session. We counted launches
in eight paired Linux ARM64 trials using local processes in place of
SSH, systemd and the API. Both versions ran six service checks and one
idle check in every trial. We didn’t time authentication or model shutdown.

## Benchmark sessions

For one quick check, run `./start.sh bench`. The leader builds a manifest
of 2,374 boxes and checks the token count before sending the prompt.
If the template changes the count, the quick check can adjust the number
of boxes. The paired tests always use fixed manifests.

We replayed the [previous quick check](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/d4b0d87fd05f8ca2d8209745669353509046680a/scripts/client.py#L144-L163)
and the [current one](../scripts/client.py) locally. We used the
[pinned tokenizer](../scripts/weights.lock.json) with the single-user
1214 chat template and thinking off. It reproduced all six input counts
from the [4K comparison](results.md#4k-prefill).

| Starting boxes | Token counts in order | Total request bytes sent to `/v1/tokenize` |
| ---: | --- | ---: |
| 1,365 | 18,868 then 32,849 | 108,983 |
| 2,374 | 32,849 | 69,122 |

Starting at the calibrated size saved one call and 36.6% of the JSON
body bytes. The chat request matched byte for byte. This test covered
prompt preparation only. The timer starts with the chat request.

Run `./start.sh bench --repeat 6` on an idle pair. The controller opens
one SSH session per Spark for the run. It checks both services and the
leader’s API before the first lookup and after each answer. Only the
leader sends prompts. It waits for the controller before each one.
If a check fails or a connection drops, the controller discards the
partial run. [Compare two profiles](tuning.md#compare-two-profiles)
with `--block 0` and `--block 1`.

We counted session starts using local workers with simulated service
and API responses. The [previous controller](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/8c8f782bd45ee9e4680292bea14d94c8937e374d/scripts/spark.py#L314-L358)
and [current controller](../scripts/spark.py) returned the same results.

| Lookups per run | Rank checks | API health checks | Previous sessions | Current sessions |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 2 | 7 | 2 |
| 3 | 8 | 4 | 15 | 2 |
| 6 | 14 | 7 | 27 | 2 |

To warm up and measure on the same two connections, run
`./start.sh bench --warmup --repeat 6`. The checks after warmup also
serve as the checks before the first scored lookup. The final JSON
reports the warmup separately.

In six alternating local comparisons with simulated services, the
[two separate commands](https://github.com/vincentkoc/deepseek-v4.1-flash-dgx-spark/blob/ad06be12f8c80de0c806540459f7f09935e89a75/scripts/spark.py#L447-L495)
started four sessions each time. The combined command started two.
All seven request bodies and six scored replies matched in every
comparison, with no errors. Both ranks passed eight checks each in
the combined run, including the check after the last lookup.

The benchmark still times each request on the leader. SSH setup is
outside the measured time to first text.

## Remote clients

On your controller, replace `spark-a` with the leader's SSH alias.
Keep the terminal open while the client is connected.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8888:127.0.0.1:8888 spark-a
```

Use `http://127.0.0.1:8888/v1` as the base URL. The server listens on
loopback. Anyone with local access to that port can submit work.
Close the forward with Ctrl-C when finished.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Busy GPU or low memory | Wait for the other workload to exit, then run `./prepare.sh --check` again. |
| No matching link | Check both IPv4 prefixes, cable state, interface selection and RoCE v2 GID. |
| Missing 4K workspace or 2K fallback | [Check the prefill settings](tuning.md#long-prompts). Stop the pair before rebuilding. |
| Missing kernel coverage | Check that the compiled kernels and both rank manifests came from the same build and settings. Preparation stops if either rank is missing a required variant. |
| Slow first start | Watch the journal below. Subsequent starts can reuse prepared images. |
| SSH interrupted | Run `./start.sh status` from the original checkout. An owned follower can be stopped with `./stop.sh` if the leader never started. |
| Unexpected service or missing receipt | Inspect the unit and recover the original controller state before changing anything. |
| Reboot | Run `./start.sh` from the original checkout. The transient units survive logout and disappear at reboot. |

On either Spark, check the service and the current launch's events.

```sh
unit=tf-deepseek-1214.service
systemctl status "$unit"
invocation=$(systemctl show "$unit" -p InvocationID --value)
test -n "$invocation" && journalctl --no-pager -o cat "_SYSTEMD_INVOCATION_ID=$invocation"
```

Both ranks must report native IB, the selected adapter and RoCE GID,
tensor parallelism and local Engram reads. A healthy HTTP endpoint can
appear before the first local read. [TensorFold opens the tables on first use](https://github.com/ashhart/TensorFold/blob/83b5b7f186570f74066f31454b43f499d54a8628/zig/src/families/deepseek_v41/forward_engram.zig#L75-L86).
If a read is missing after the startup request, check the tables on the
affected rank before running a benchmark.

The supervisor stops its own engine below 1 GiB of available memory or
after four seconds below 2 GiB.
Check both hosts before restarting after a memory stop.

## Test a change

Run the suite from the repository root. The tests call controller functions
directly, so use the same private file permissions as the CLI:

```sh
(umask 077; cd scripts && python3 -B -m unittest discover -s ../tests)
```

Use Linux arm64 to include the filesystem tests. The suite uses synthetic
inputs and needs no GPU or SSH access.
