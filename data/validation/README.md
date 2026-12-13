[六批数据总表与复核方法](inventory.md)覆盖全部正式实验。下文只核验早期四份档案。

# Brutus snapshot audit

Run `python /path/to/data/validation/audit_endpoints.py` from the folder containing the four original ZIPs with Python 3.12 and NumPy 2.3.5. Leave assertions enabled. The script reads the archives in memory. The original ZIPs are external inputs.

| Archive | Unique audit IDs | Accepted endpoints |
| --- | ---: | ---: |
| brutus-4000.zip | 4000 | 3180 |
| brutus-deep-short-pilot.zip | 1200 | 1024 |
| brutus-stage-a.zip | 1200 | 977 |
| brutus-broad-v1.zip | 3600 | 2871 |
| Total | 10000 | 8052 |

The 8052 include related perturbations. Training combines 2259 + 832 + 700 + 1597 accepted rows. Broad validation and test have 278 and 577 accepted rows. The script checks ZIP CRCs, included Stage A and Broad checksums, cross-campaign ID overlap, duplicate accepted feature vectors, recorded family roles, the Broad size-only manifest and endpoint geometry. It does not re-integrate trajectories or certify the earliest crossing.
