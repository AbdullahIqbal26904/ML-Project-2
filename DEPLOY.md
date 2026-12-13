# Deploying on a VPS with Docker (e.g. Hostinger KVM)

The stack has two containers:

```
Internet ──► Caddy (ports 80/443, automatic HTTPS) ──► app (Streamlit, port 8501, internal only)
```

The image holds only the app code, `src/`, the pinned dependencies and the trained `artifacts/` (~4 MB).
No dataset, no training code: the container **never retrains**. It loads the saved model once at start-up.

**Server requirements:** Ubuntu 22.04/24.04, ≥ 2 GB RAM (the app uses ~0.6–1 GB), ~4 GB free disk for the image.

---

## 1. Prepare the server (once)

1. In **hPanel → VPS**, note the server **IP address**. If you like, reinstall with the *Ubuntu 24.04 with Docker* template
   (then skip step 3).
2. SSH in from your Mac:
   ```bash
   ssh root@<VPS-IP>
   ```
3. Install Docker and the Compose plugin:
   ```bash
   curl -fsSL https://get.docker.com | sh
   docker --version && docker compose version
   ```
4. Open the firewall for web traffic (keep SSH open!):
   ```bash
   ufw allow OpenSSH && ufw allow 80/tcp && ufw allow 443/tcp && ufw allow 443/udp && ufw --force enable
   ```
   If the hPanel firewall is enabled for this VPS, add rules for TCP 80 and 443 there as well.

## 2. (Optional) Domain + HTTPS
At your DNS provider (Hostinger: *Domains → DNS / Nameservers*), add an **A record** such as `fraud.yourdomain.com → <VPS-IP>`.
Caddy obtains and renews a Let's Encrypt certificate automatically on the first request. With no domain, the app is served on
`http://<VPS-IP>/` (HTTP only).

## 3. Copy the project to the server
**Option A: from GitHub** (after pushing the repo; `artifacts/` must be committed):
```bash
git clone https://github.com/AbdullahIqbal26904/ML-Project-2.git /opt/baf-app && cd /opt/baf-app
```

**Option B: straight from your Mac** (no GitHub needed). Run this **on the Mac**, in the project folder:
```bash
rsync -av --exclude '.venv' --exclude 'data' --exclude 'results' --exclude 'notebooks' \
      --exclude '*.pdf' --exclude '.git' ./ root@<VPS-IP>:/opt/baf-app/
```

## 4. Configure and start
```bash
cd /opt/baf-app
cp .env.example .env
nano .env                     # uncomment and set DOMAIN=fraud.yourdomain.com  (or leave it commented for IP-only HTTP)
docker compose up -d --build  # first build takes ~3-6 min (downloads ~1 GB of Python wheels)
docker compose ps             # app should become "healthy", then caddy starts
```
Open `https://fraud.yourdomain.com` (or `http://<VPS-IP>/`).

## 5. Operate
| Task | Command |
|---|---|
| Logs | `docker compose logs -f app` / `docker compose logs -f caddy` |
| Status / health | `docker compose ps` |
| Restart | `docker compose restart app` |
| Deploy a new version (code or new `artifacts/`) | `git pull` (or re-run rsync), then `docker compose up -d --build` |
| Stop | `docker compose down` (keeps certificates in the `caddy_data` volume) |
| Free disk from old images | `docker image prune -f` |

Containers restart automatically after a crash or a server reboot (`restart: unless-stopped`).

## 6. Troubleshooting
* **`app` stays "starting"/"unhealthy":** check `docker compose logs app`. The first start loads SHAP/numba and can take up to ~60 s.
* **Port 80/443 already in use:** another web server (Apache/nginx) is running. Stop it: `systemctl disable --now apache2 nginx`.
* **No HTTPS certificate:** check that the A record points to this IP (`dig +short fraud.yourdomain.com`) and that ports 80 and 443
  are open. Then run `docker compose logs caddy`.
* **Page loads but stays blank / "connecting":** WebSockets are blocked. Make sure traffic goes through Caddy, which proxies them
  automatically. Don't put another proxy in front without WebSocket support.
* **Out of memory on a 1 GB VPS:** add swap (`fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile`).

## Deploying next to an existing site (server already has a proxy on 80/443)
Do **not** use `docker-compose.yml` there: its Caddy would fight the existing proxy for ports 80/443. Use the app-only
`docker-compose.shared.yml` instead. It joins the existing proxy's Docker network (set `PROXY_NETWORK` in `.env` to its name)
and publishes the app only on `127.0.0.1:8502`.

```bash
# find the existing proxy container's network and Caddyfile
docker inspect <caddy-container> --format '{{range $k,$v := .NetworkSettings.Networks}}{{$k}} {{end}}'
docker inspect <caddy-container> --format '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{"\n"}}{{end}}'

cd /opt/baf-app
echo "PROXY_NETWORK=<that-network>" >> .env
docker compose -f docker-compose.shared.yml up -d --build
docker exec <caddy-container> wget -qO- http://baf-app:8501/_stcore/health     # → ok
```
Add a site block to the existing Caddyfile, then restart that Caddy container (a reload is enough if the file was edited in place,
e.g. with nano; `sed -i` replaces the file and a bind-mounted container keeps seeing the old one until it restarts):
```
fraud.<IP-with-dashes>.sslip.io {        # or a real subdomain whose A record points to the server
	encode gzip
	reverse_proxy baf-app:8501
}
```
* The service is deliberately called `baf-app`, not `app`: the service name becomes a DNS alias on the shared network and must not
  clash with the other project's upstream names.
* If the other project is recreated with `docker compose down`, its network is rebuilt. Then run
  `docker compose -f docker-compose.shared.yml up -d` again so the app rejoins it.
* Update: re-sync the code, then `docker compose -f docker-compose.shared.yml up -d --build`.

## Run the container without Compose (quick test)
```bash
docker build -t baf-fraud-xai .
docker run --rm -p 8501:8501 baf-fraud-xai      # → http://localhost:8501
```
