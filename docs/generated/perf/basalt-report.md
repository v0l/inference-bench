| config | conv decode | struct decode | prose decode |
|---|---|---|---|
| basalt-plain | 78.7 (78.3 to 79.0, n=3) | 75.9 (75.2 to 76.3, n=3) | 74.8 (74.7 to 74.9, n=3) |
| basalt-spec | 242.8 (242.5 to 243.3, n=3) | 666.9 (663.4 to 673.6, n=3) | 176.3 (176.1 to 176.6, n=3) |
| ours-mtp | 99.7 (99.6 to 99.8, n=3) | 115.8 (115.8 to 115.9, n=3) | 88.2 (87.9 to 88.3, n=3) |
| ours-plain | 42.3 (42.2 to 42.4, n=3) | 41.4 (41.4 to 41.5, n=3) | 41.4 (41.4 to 41.5, n=3) |

| config | prefill 512 tok/s | prefill 4096 tok/s | prefill 32768 tok/s | warm ttft 512 s | warm ttft 4096 s | warm ttft 32768 s |
|---|---|---|---|---|---|---|
| basalt-plain | 5014.1 (4997.7 to 5039.9, n=3) | 10935.0 (10834.1 to 11012.3, n=3) | 7446.2 (7408.4 to 7467.1, n=3) | 0.1 (0.1 to 0.1, n=3) | 0.1 (0.1 to 0.1, n=3) | 0.1 (0.1 to 0.1, n=3) |
| basalt-spec | 5014.3 (4994.0 to 5026.0, n=3) | 11209.1 (11175.1 to 11275.4, n=3) | 8404.3 (8367.2 to 8451.7, n=3) | 0.1 (0.1 to 0.1, n=3) | 0.1 (0.1 to 0.1, n=3) | 0.1 (0.1 to 0.1, n=3) |
| ours-mtp | 2676.2 (2636.0 to 2700.3, n=3) | 3835.0 (3780.0 to 3866.3, n=3) | 3320.2 (3289.9 to 3348.1, n=3) | 0.0 (0.0 to 0.0, n=3) | 0.0 (0.0 to 0.0, n=3) | 0.1 (0.1 to 0.1, n=3) |
| ours-plain | 2797.2 (2789.5 to 2803.9, n=3) | 4013.5 (3998.1 to 4024.9, n=3) | 3590.8 (3570.7 to 3610.5, n=3) | 0.0 (0.0 to 0.0, n=3) | 0.0 (0.0 to 0.0, n=3) | 0.1 (0.1 to 0.1, n=3) |

| config | load s | peak process VRAM MiB | prompt tokens at 512, 4096 |
|---|---|---|---|
| basalt-plain | 43.7 (42.0 to 46.0, n=3) | 19284.0 (19284.0 to 19284.0, n=3) | 502, 4086, 32758 |
| basalt-spec | 47.7 (47.0 to 48.0, n=3) | 21762.0 (21762.0 to 21762.0, n=3) | 502, 4086, 32758 |
| ours-mtp | 48.3 (44.0 to 55.0, n=3) | 38076.0 (38076.0 to 38076.0, n=3) | 503, 4086, 32758 |
| ours-plain | 54.0 (45.0 to 64.0, n=3) | 36314.0 (36314.0 to 36314.0, n=3) | 502, 4086, 32758 |

| pair | fixture | first diverging token (common prefix tokens of the greedy reply), per round |
|---|---|---|
| basalt-spec vs ours-mtp | conv | [21, 21, 21] |
| basalt-spec vs ours-mtp | struct | [2048, 2048, 2048] |
| basalt-spec vs ours-mtp | prose | [5, 5, 5] |
| basalt-plain vs ours-plain | conv | [21, 21, 21] |
| basalt-plain vs ours-plain | struct | [1, 1, 1] |
| basalt-plain vs ours-plain | prose | [5, 5, 5] |
| basalt-spec vs basalt-plain | conv | [1200, 1200, 1200] |
| basalt-spec vs basalt-plain | struct | [2048, 2048, 2048] |
| basalt-spec vs basalt-plain | prose | [1200, 1200, 1200] |
| ours-mtp vs ours-plain | conv | [24, 24, 24] |
| ours-mtp vs ours-plain | struct | [1, 1, 1] |
| ours-mtp vs ours-plain | prose | [11, 11, 11] |

| config | fixture | completion tokens per round |
|---|---|---|
| basalt-plain | conv | [1200, 1200, 1200] |
| basalt-plain | struct | [2048, 2048, 2048] |
| basalt-plain | prose | [1200, 1200, 1200] |
| basalt-spec | conv | [1200, 1200, 1200] |
| basalt-spec | struct | [2048, 2048, 2048] |
| basalt-spec | prose | [1200, 1200, 1200] |
| ours-mtp | conv | [1156, 1156, 1156] |
| ours-mtp | struct | [2048, 2048, 2048] |
| ours-mtp | prose | [1200, 1200, 1200] |
| ours-plain | conv | [1178, 1178, 1178] |
| ours-plain | struct | [2048, 2048, 2048] |
| ours-plain | prose | [1200, 1200, 1200] |
