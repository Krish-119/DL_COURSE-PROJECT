# V2 file inventory

| Path | Contents |
| --- | --- |
| v2/web/ | Seven-section offline research interface |
| v2/server.py | Loopback web server and local checkpoint inference |
| v2/launch-demo.cmd | Windows launcher |
| v2/requirements.txt and v2/README.md | Runtime dependencies and instructions |
| v2/smoke_test.py and HANDOFF_V2/frontend-smoke.cjs | Windows HTTP tests and browser checks |
| v2/m2/ | Candidate code, scratch GPU trainer, notebook and smoke check |
| v2/research/ | Empirical failure analysis, derived summaries and academic report |
| HANDOFF_V2/ | Transfer documents, current status, experiment and dataset manifests, verified results, prompt and ZIPs |
| v2/verify_release.py | Whitelisted archive builder and extracted-project smoke check |

Each release ZIP contains a FILE_INVENTORY.json mapping each packaged file to its SHA-256 digest. RELEASE_VERIFICATION.json records the archive digests and test state. The original V1 project remains available in the project root.
