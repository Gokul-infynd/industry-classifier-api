// PM2 process definition. Runs the venv's uvicorn binary directly
// (interpreter: "none" -- it's already an executable with its own shebang,
// not a Node script) so PM2 supervises it like any other process: restarts
// on crash, structured logs, survives terminal close.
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
  ],
};
