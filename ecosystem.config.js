// PM2 process definition. Runs the venv binary directly
// (interpreter: "none" -- it's an executable with its own shebang, not a
// Node script) so PM2 supervises it like any other process: restarts on
// crash, structured logs, survives terminal close.
//
// One app: the FastAPI service. It serves both the classification API
// (/classify, /classify/bulk) and the admin panel (/admin -- a single HTML
// page with its JSON API under /api/admin/*). The batch processor and
// syncer daemon threads run inside this same process -- see the engine
// leader guard in run/engine.py, which makes sure they run in exactly ONE
// of the --workers processes.
//
// Worker count is auto-scaled by start.sh to the host (CPU cores AND free
// RAM, with APP_WORKERS as an override) so the same checkout uses all cores
// on a big server and a sane slice on a small box.
const APP_WORKERS = parseInt(process.env.APP_WORKERS || "4", 10);
const THREADS = process.env.OMP_NUM_THREADS || "1";

module.exports = {
  apps: [
    {
      name: "industry-classifier-api",
      cwd: __dirname,
      script: ".venv/bin/uvicorn",
      // --workers N: one process per request lane. A single process is
      // GIL-bound (measured ~17 req/s / ~1-2 cores); N workers run requests
      // truly in parallel, so throughput scales ~linearly with cores.
      // Per-worker BLAS/OpenMP thread limits (cores / workers) keep total
      // compute threads near the core ceiling instead of oversubscribing.
      args: `main:app --host 0.0.0.0 --port ${process.env.APP_PORT || 20128} --workers ${APP_WORKERS}`,
      interpreter: "none",
      autorestart: true,
      max_restarts: 10,
      restart_delay: 3000,
      kill_timeout: 30000,
      max_memory_restart: "4G",
      out_file: "logs/out.log",
      error_file: "logs/error.log",
      merge_logs: true,
      time: true,
      env: {
        OMP_NUM_THREADS: THREADS,
        MKL_NUM_THREADS: THREADS,
        OPENBLAS_NUM_THREADS: THREADS,
        OMP_WAIT_POLICY: "PASSIVE",
      },
    },
  ],
};
