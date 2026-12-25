# V2 scientific decisions and transfer

Work in C:\Users\ariha\Documents\ChatGPT\dl. Version 1 remains the recovery point. Its verified submission archive SHA-256 is 3012f1cef5417e04562378b4ac4efc700af6938925f991de1932276e791e45c5. Keep all new work under v2 and HANDOFF_V2. The original instructions are in BRIEF.txt.

## Evaluation policy

The official 2019 LA evaluation and the 1,200-trial In-the-Wild audit both informed the design. Label both historical. The operating-point human false-positive rates of 96.5% and 85.67% on the audit show that development calibration transfers poorly. The difference in score ranking and the difference in operating threshold require separate analysis. These observations alone cannot identify a generator, noise condition or fusion change as the cause.

Isolate a single M2 change. Learn a convex gate on complete branch readouts with equal initial contributions. Keep the data recipe and optimizer matched. Preserve B0 as reference. Treat augmentation and longer-window inference as subsequent separate experiments. Freeze candidate, calibration, decision thresholds, speaker groups and trial IDs before independent scoring. Require lower independent EER with a paired speaker-bootstrap interval below zero against B0 and assess false alarms at frozen thresholds. Replicate across seeds before claiming a robust architecture gain.

Reserve ASVspoof 5 evaluation for independent verification. Check speaker and audio overlap and protocol access before use. The [official record](https://zenodo.org/records/14498691) lists 142.3 GB and ODC Attribution v1.0. The [WaveFake release](https://zenodo.org/records/5642694) lists CC BY-SA 4.0 and a 28.9 GB generated archive. It requires genuine controls and careful speaker matching. Neither record establishes local data availability. Keep all corpus audio out of both ZIPs.

## Coordination

Sol owns UI, backend and M2 in separate workstreams. Helium owns analysis and packaging. Astra percentage unavailable. Antigravity reported 33% weekly remaining at the first check. Headless Helium could not request shell permission. Interactive Helium uses session-only approvals with paid credits disabled. Never copy sessions or secrets into a handoff. Use existing experiment outputs and check the dated status files before any new job.
ASVspoof 5 protocols downloaded to HANDOFF_V2/asv5-protocols.tar.gz and verified against published MD5 865d0e894ea9f686f0f37e5ae3ae3616. Archive inventory confirms train, dev and eval track 1 TSVs. Held-out audio and trial labels unopened. Exclude this archive from redistribution. Local free space measured 92.0 GB. Use a verified partial transfer or a cloud mount for audio.
