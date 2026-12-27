# Deployment
Camera access needs **HTTPS** (or localhost). Always set `ISL_ACCESS_TOKEN` on a public server.

| Part | Option | Cost (checked 2026-12, re-check) |
|---|---|---|
| Website | Render static site, or served by the API itself | free |
| API + model | any Docker host with >= 4 GB RAM; GPU for usable model latency | paid |
| Render free web service | 512 MB / 0.1 CPU, sleeps | **cannot run it** |
| Hugging Face Docker Space, cpu-basic | needs a PRO subscription | paid |
| Your own PC + a tunnel (e.g. Cloudflare Tunnel) | free HTTPS URL, only while the PC is on | free |

- Render: connect the repository, apply `render.yaml`, fill the two URL variables.
- Docker: `docker build -f deploy/Dockerfile -t isl . && docker run -p 8000:8000 -e ISL_ACCESS_TOKEN=... -v ./models/current:/app/models/current isl`
- Tunnel: set a token in `.env`, run START.bat, then `cloudflared tunnel --url http://localhost:8000`.
  Keep `ISL_ENABLE_RECORDING=0` when public.

The Dockerfile and render.yaml have **not** been built or deployed yet.
