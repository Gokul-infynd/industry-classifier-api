// PM2 process definitions. Runs the venv binaries directly
// (interpreter: "none" -- they're executables with their own shebangs, not
// Node scripts) so PM2 supervises them like any other process: restarts on
// crash, structured logs, survives terminal close.
//
// Two apps:
//   industry-classifier-api    -- the FastAPI bulk classification service
//   industry-classifier-admin  -- the Streamlit admin panel (run/app.py)
module.exports = {
  apps: [
    {
      name: "industry-classifier-api",
      cwd: __dirname,
      script: ".venv/bin/uvicorn",
      args: "main:app --host 0.0.0.0 --port 2000",
      interpreter: "none",
      autorestart: true,
      max_restarts: 10,
      restart_delay: 3000,
      out_file: "logs/out.log",
      error_file: "logs/error.log",
      merge_logs: true,
      time: true,
    },
    {
      name: "industry-classifier-admin",
      cwd: __dirname,
      script: ".venv/bin/streamlit",
      // fileWatcherType none: under PM2 the hot-reload watcher is unreliable
      // (it served stale UI after code edits). Apply changes deterministically
      // with `pm2 restart industry-classifier-admin` (or ./restart.sh).
      args: "run run/app.py --server.headless true --server.address 0.0.0.0 --server.port 8501 --browser.gatherUsageStats false --server.fileWatcherType none",
      interpreter: "none",
      autorestart: true,
      max_restarts: 10,
      restart_delay: 3000,
      out_file: "logs/admin.out.log",
      error_file: "logs/admin.error.log",
      merge_logs: true,
      time: true,
    },
  ],
};
