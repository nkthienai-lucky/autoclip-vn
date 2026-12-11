# Architecture Decision Records

Short records of backend decisions that are already in the code: the context, the options, what was chosen and what
it costs. Each ADR is dated by the commit that introduced the decision. Where the reasoning was never written down,
the ADR says "rationale reconstructed from code". New ADRs start from [0000-template.md](0000-template.md).

| ADR | Decision | Date |
|---|---|---|
| [0001](0001-sqlite-wal-job-store.md) | SQLite in WAL mode with `BEGIN IMMEDIATE` as the job store | 2026-12-01 |
| [0002](0002-cross-process-lease-scheduler.md) | Cross-process resource leases stored in SQLite | 2026-12-01 |
| [0003](0003-sse-for-job-progress.md) | Server-Sent Events (not WebSocket) for job progress | 2026-12-01 |
| [0004](0004-stage-graph-and-content-keyed-cache.md) | Stage graph executor with a content-keyed artifact cache | 2026-12-01 |
| [0005](0005-static-ffmpeg-in-docker-image.md) | Static ffmpeg binary in the Docker image | 2026-12-06 |
| [0006](0006-secrets-in-local-files.md) | Secrets in local `0600` files, masked in API responses | 2026-12-01 |

Background material (Vietnamese): the design spec
[`docs/superpowers/specs/2026-12-01-autoclip-upgrade-design.md`](../superpowers/specs/2026-12-01-autoclip-upgrade-design.md),
the D1 plan [`docs/superpowers/plans/2026-12-01-d1-parallel-core.md`](../superpowers/plans/2026-12-01-d1-parallel-core.md)
and the measurements in [`docs/superpowers/bench/`](../superpowers/bench/).
