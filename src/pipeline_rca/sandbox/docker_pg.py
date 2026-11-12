"""Disposable PostgreSQL sandbox manager (Colima/Docker PG16 + local ephemeral fallback).

Starts ONE session-scoped Postgres instance per CLI/eval run and isolates every
verification attempt inside its own fresh database (`CREATE DATABASE` -> seed ->
`dbt build` -> `DROP DATABASE` in ~15 ms).
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import psycopg
from psycopg import sql
import yaml


@dataclass(frozen=True)
class PostgresConnectionConfig:
    """Connection parameters for the active session Postgres sandbox."""

    host: str
    port: int
    user: str
    password: str
    admin_db: str
    backend_kind: str  # "docker-pg16" | "local-ephemeral-pg"
    server_version: str
    socket_hint: str = ""

    def dsn(self, dbname: str | None = None) -> str:
        target = dbname or self.admin_db
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{target}"


@dataclass(frozen=True)
class SandboxDatabase:
    """Handle to an isolated per-attempt Postgres database."""

    config: PostgresConnectionConfig
    dbname: str

    @property
    def dsn(self) -> str:
        return self.config.dsn(self.dbname)

    def execute(self, statement: str, params: tuple[Any, ...] | None = None) -> None:
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)

    def query_rows(self, statement: str, params: tuple[Any, ...] | None = None) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)
                return list(cur.fetchall())

    def query_scalar(self, statement: str, params: tuple[Any, ...] | None = None) -> Any:
        rows = self.query_rows(statement, params)
        if not rows or not rows[0]:
            return None
        return rows[0][0]

    def write_dbt_profiles(self, profiles_dir: Path, profile_name: str = "rca_ref", schema: str = "analytics") -> Path:
        """Write an isolated profiles.yml targeting this ephemeral database."""
        profiles_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            profile_name: {
                "target": "sandbox",
                "outputs": {
                    "sandbox": {
                        "type": "postgres",
                        "host": self.config.host,
                        "port": self.config.port,
                        "user": self.config.user,
                        "pass": self.config.password,
                        "dbname": self.dbname,
                        "schema": schema,
                        "threads": 4,
                    }
                },
            }
        }
        out_file = profiles_dir / "profiles.yml"
        out_file.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return out_file


def discover_docker_host() -> str | None:
    """Resolve active Docker or Colima Unix socket if reachable."""
    candidates: list[str] = []
    env_host = os.environ.get("DOCKER_HOST")
    if env_host:
        candidates.append(env_host)

    home = Path.home()
    socket_paths = [
        home / ".colima" / "default" / "docker.sock",
        home / ".docker" / "run" / "docker.sock",
        Path("/var/run/docker.sock"),
    ]
    for sock in socket_paths:
        if sock.exists():
            candidates.append(f"unix://{sock}")

    docker_bin = shutil.which("docker")
    if not docker_bin:
        return None

    for host_uri in candidates:
        env = {**os.environ, "DOCKER_HOST": host_uri}
        proc = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return host_uri
    return None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_pg_bindir() -> Path | None:
    """Locate Postgres server binaries (`initdb`, `pg_ctl`) on macOS/Linux."""
    initdb_in_path = shutil.which("initdb")
    pg_ctl_in_path = shutil.which("pg_ctl")
    if initdb_in_path and pg_ctl_in_path:
        return Path(initdb_in_path).parent

    search_roots = [
        Path("/opt/homebrew/opt/postgresql@16/bin"),
        Path("/opt/homebrew/opt/postgresql@15/bin"),
        Path("/opt/homebrew/opt/postgresql@14/bin"),
        Path("/usr/local/opt/postgresql@16/bin"),
        Path("/usr/local/opt/postgresql@14/bin"),
    ]
    for candidate in search_roots:
        if (candidate / "initdb").exists() and (candidate / "pg_ctl").exists():
            return candidate
    return None


def _short_scratch_parent() -> Path:
    """Return a short temp directory path so Unix domain sockets stay <103 bytes on macOS."""
    preferred = os.environ.get("TMPDIR") or "/tmp"
    base = Path(preferred)
    if len(str(base)) > 65 and Path("/tmp").exists():
        base = Path("/tmp")
    base.mkdir(parents=True, exist_ok=True)
    return base


class PostgresSandboxManager:
    """Manages a session-scoped disposable Postgres server and fast per-attempt DBs."""

    def __init__(
        self,
        backend: str = "auto",
        docker_image: str = "postgres:16-alpine",
    ) -> None:
        if backend not in {"auto", "docker", "local"}:
            raise ValueError(f"Unsupported sandbox backend: {backend}")
        self.requested_backend = backend
        self.docker_image = docker_image
        self.config: PostgresConnectionConfig | None = None
        self._container_id: str | None = None
        self._docker_env: dict[str, str] | None = None
        self._local_dir: Path | None = None
        self._pg_bindir: Path | None = None
        self._closed = False

    def __enter__(self) -> "PostgresSandboxManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def start(self) -> PostgresConnectionConfig:
        if self.config is not None:
            return self.config

        docker_uri = discover_docker_host() if self.requested_backend in {"auto", "docker"} else None
        if self.requested_backend == "docker" and not docker_uri:
            raise RuntimeError(
                "Docker/Colima daemon is not reachable. Start it with `colima start` "
                "or pass `--backend auto` to allow local ephemeral Postgres."
            )

        if docker_uri:
            self.config = self._start_docker(docker_uri)
        else:
            self.config = self._start_local_ephemeral()

        atexit.register(self.stop)
        return self.config

    def _start_docker(self, docker_uri: str) -> PostgresConnectionConfig:
        docker_bin = shutil.which("docker")
        assert docker_bin is not None
        env = {**os.environ, "DOCKER_HOST": docker_uri}
        self._docker_env = env

        user = "rca_user"
        password = f"rca_{uuid.uuid4().hex[:12]}"
        container_name = f"pipeline-rca-pg16-{uuid.uuid4().hex[:8]}"

        proc = subprocess.run(
            [
                docker_bin,
                "run",
                "-d",
                "--rm",
                "--name",
                container_name,
                "--label",
                "app=pipeline-rca-sandbox",
                "-e",
                f"POSTGRES_USER={user}",
                "-e",
                f"POSTGRES_PASSWORD={password}",
                "-e",
                "POSTGRES_DB=postgres",
                "-p",
                "127.0.0.1::5432",
                self.docker_image,
                "-c",
                "fsync=off",
                "-c",
                "synchronous_commit=off",
                "-c",
                "full_page_writes=off",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self._container_id = proc.stdout.strip()

        port_proc = subprocess.run(
            [docker_bin, "port", self._container_id, "5432/tcp"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        port_line = port_proc.stdout.strip().splitlines()[0]
        host_port = int(port_line.rsplit(":", 1)[1])

        version = self._wait_until_ready("127.0.0.1", host_port, user, password, "postgres")
        return PostgresConnectionConfig(
            host="127.0.0.1",
            port=host_port,
            user=user,
            password=password,
            admin_db="postgres",
            backend_kind="docker-pg16",
            server_version=version,
            socket_hint=docker_uri,
        )

    def _start_local_ephemeral(self) -> PostgresConnectionConfig:
        bindir = _find_pg_bindir()
        if bindir is None:
            raise RuntimeError(
                "Neither a running Docker/Colima daemon nor local Postgres binaries (`initdb`/`pg_ctl`) "
                "were found. Run `colima start` or install postgresql."
            )
        self._pg_bindir = bindir

        scratch_root = Path(tempfile.mkdtemp(prefix="rca_pg_", dir=_short_scratch_parent()))
        self._local_dir = scratch_root
        datadir = scratch_root / "data"
        sockdir = scratch_root / "sock"
        logfile = scratch_root / "pg.log"
        sockdir.mkdir(parents=True, exist_ok=True)

        user = "rca_user"
        password = "rca_local_pass"
        pwfile = scratch_root / "pw.txt"
        pwfile.write_text(password + "\n", encoding="utf-8")

        subprocess.run(
            [
                str(bindir / "initdb"),
                "-D",
                str(datadir),
                "-U",
                user,
                "--pwfile",
                str(pwfile),
                "-A",
                "trust",
                "-E",
                "UTF8",
                "--no-locale",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        pwfile.unlink(missing_ok=True)

        port = _find_free_port()
        pg_opts = f"-F -p {port} -h 127.0.0.1 -k {sockdir}"
        subprocess.run(
            [
                str(bindir / "pg_ctl"),
                "-D",
                str(datadir),
                "-l",
                str(logfile),
                "-o",
                pg_opts,
                "-w",
                "start",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        version = self._wait_until_ready("127.0.0.1", port, user, password, "postgres")
        return PostgresConnectionConfig(
            host="127.0.0.1",
            port=port,
            user=user,
            password=password,
            admin_db="postgres",
            backend_kind="local-ephemeral-pg",
            server_version=version,
            socket_hint=str(sockdir),
        )

    @staticmethod
    def _wait_until_ready(
        host: str, port: int, user: str, password: str, dbname: str, timeout_s: float = 25.0
    ) -> str:
        deadline = time.monotonic() + timeout_s
        dsn = f"postgresql://{user}:{password}@{host}:{port}/{dbname}"
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                with psycopg.connect(dsn, connect_timeout=2) as conn:
                    with conn.cursor() as cur:
                        cur.execute("SHOW server_version;")
                        row = cur.fetchone()
                        return str(row[0]) if row else "unknown"
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(0.15)
        raise RuntimeError(f"Postgres sandbox failed readiness check within {timeout_s}s: {last_err}")

    @contextmanager
    def ephemeral_database(self, prefix: str = "rca") -> Iterator[SandboxDatabase]:
        """Create an isolated database in ~15 ms and drop it deterministically on exit."""
        cfg = self.start()
        clean_prefix = re.sub(r"[^a-z0-9_]", "_", prefix.lower())[:24].strip("_") or "rca"
        dbname = f"{clean_prefix}_{uuid.uuid4().hex[:8]}"

        with psycopg.connect(cfg.dsn(), autocommit=True) as admin_conn:
            with admin_conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))

        handle = SandboxDatabase(config=cfg, dbname=dbname)
        try:
            yield handle
        finally:
            try:
                with psycopg.connect(cfg.dsn(), autocommit=True) as admin_conn:
                    with admin_conn.cursor() as cur:
                        cur.execute(
                            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                            "WHERE datname = %s AND pid <> pg_backend_pid();",
                            (dbname,),
                        )
                        cur.execute(
                            sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(dbname))
                        )
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._container_id and self._docker_env:
            docker_bin = shutil.which("docker")
            if docker_bin:
                subprocess.run(
                    [docker_bin, "rm", "-f", self._container_id],
                    env=self._docker_env,
                    capture_output=True,
                    text=True,
                )
            self._container_id = None

        if self._local_dir and self._pg_bindir:
            datadir = self._local_dir / "data"
            if datadir.exists():
                subprocess.run(
                    [str(self._pg_bindir / "pg_ctl"), "-D", str(datadir), "-m", "immediate", "stop"],
                    capture_output=True,
                    text=True,
                )
            shutil.rmtree(self._local_dir, ignore_errors=True)
            self._local_dir = None
        self.config = None
