"""Serve a local SeedVR2 test package and exercise the asynchronous x2 restoration route."""
import argparse
import json
import os
import resource
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from PIL import Image, ImageOps


def check(server, home, package, image, output, fixture_one_block):
    output.mkdir()
    model = "seedvr2-one-block-fixture" if fixture_one_block else "seedvr2-3b-still"
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    config = output / "config.yaml"
    config.write_text(f"""server:
  host: 127.0.0.1
  port: {port}
  http-threads: 4
  kernels: libref
  debug-accept-reference-kernels: true
models:
  {model}:
    model: {json.dumps(str(package.resolve()))}
    max-num-seqs: 1
    default-max-tokens: 1
    tp: 1
""")
    with Image.open(image) as source:
        ImageOps.fit(source.convert("RGB"), (16, 16), method=Image.Resampling.LANCZOS).save(output / "source.png")

    def get(path):
        with urlopen(base + path, timeout=10) as response:
            return response.read()

    with (output / "server.log").open("w") as log:
        process = subprocess.Popen([server, "--config", config], stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, "RADIANCE_HOME": home})
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError(f"server exited {process.returncode}, see {output / 'server.log'}")
                try:
                    models = json.loads(get("/v1/models"))["data"]
                    break
                except URLError:
                    time.sleep(0.5)
            else:
                raise TimeoutError("server startup")
            assert len(models) == 1 and models[0]["id"] == model
            assert models[0]["capabilities"]["restoration"]["scales"] == [1, 2, 4]
            body = output / "submitted.json"
            status = subprocess.check_output(["curl", "--silent", "--show-error", "--max-time", "30",
                                               "-F", f"model={model}", "-F", "scale=2",
                                               "-F", f"source=@{output / 'source.png'};type=image/png",
                                               "-o", body, "-w", "%{http_code}", base + "/v1/upscales"], text=True)
            assert status == "202", (status, body.read_text())
            job = json.loads(body.read_text())
            url = "/v1/upscales/" + job["id"]
            states = []
            with (output / "memory.jsonl").open("w") as samples:
                for _ in range(1800):
                    state = json.loads(get(url))
                    if not states or states[-1] != state["status"]:
                        states.append(state["status"])
                    names = {"VmRSS", "VmHWM", "RssAnon", "RssFile", "MemAvailable", "SwapFree"}
                    snapshot = {}
                    for file in (Path("/proc/meminfo"), Path(f"/proc/{process.pid}/status")):
                        for line in file.read_text().splitlines():
                            key, _, value = line.partition(":")
                            if key in names:
                                snapshot[key] = int(value.split()[0])
                    print(json.dumps(snapshot), file=samples, flush=True)
                    if state["status"] in ("completed", "failed", "cancelled"):
                        break
                    time.sleep(0.5)
            assert state["status"] == "completed" and state["progress"] == 100, state
            assert (state["width"], state["height"], state["scale"]) == (32, 32, 2)
            (output / "completed.json").write_text(json.dumps(state))
            png = output / "output.png"
            png.write_bytes(get(url + "/content"))
            with Image.open(png) as result:
                assert result.format == "PNG" and result.size == (32, 32)
                (output / "output.rgb").write_bytes(result.convert("RGB").tobytes())
            print(f"POST 202, GET {' → '.join(states)}, retrieved {result.size[0]}×{result.size[1]} PNG")
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    print(f"Peak child RSS {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss} KiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("server", "home", "package", "image", "output"):
        p.add_argument(key, type=str if key == "home" else Path)
    p.add_argument("--fixture-one-block", action="store_true")
    check(**vars(p.parse_args()))
