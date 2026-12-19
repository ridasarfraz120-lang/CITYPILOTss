<!-- Asjid Siddique (511847) | Ibrahim Masood (511880) -->
**Asjid Siddique (511847) | Ibrahim Masood (511880)**

| algorithm   | solved   |   cost |   moves |   nodes_expanded |   stored_states |   largest_frontier |   runtime_ms |   peak_memory_KB | twists                |
|:------------|:---------|-------:|--------:|-----------------:|----------------:|-------------------:|-------------:|-----------------:|:----------------------|
| UCS         | True     |    165 |      86 |             6549 |            6820 |                313 |       232.82 |            988.7 | no twists             |
| A* ours     | True     |    165 |      86 |             1174 |            1344 |                180 |        54.13 |            283.9 | no twists             |
| A* farthest | True     |    165 |      86 |             1537 |            1720 |                204 |        56.66 |            208   | no twists             |
| A* nearest  | True     |    165 |      86 |             3064 |            3319 |                279 |        98.72 |            473.4 | no twists             |
| Greedy ours | True     |    225 |     101 |              232 |             338 |                107 |         5.42 |            137.7 | no twists             |
| A* ours     | True     |    165 |      86 |             2537 |            6336 |                666 |       157.84 |           1672.9 | fuel (assigned)       |
| A* farthest | True     |    165 |      86 |             3340 |            8319 |                965 |       193.36 |           1757   | fuel (assigned)       |
| Greedy ours | True     |    225 |     101 |            35633 |           43647 |               8015 |      1282.12 |           9956.1 | fuel (assigned)       |
| UCS         | True     |    190 |      86 |             6605 |            6866 |                295 |       147.16 |            985.1 | wind_drift (assigned) |
| A* ours     | True     |    190 |      86 |             1444 |            1618 |                185 |        78.5  |            309.3 | wind_drift (assigned) |
| A* farthest | True     |    190 |      86 |             1916 |            2166 |                264 |        92.2  |            244.8 | wind_drift (assigned) |
| A* nearest  | True     |    190 |      86 |             3331 |            3645 |                336 |        99.7  |            517.6 | wind_drift (assigned) |
| Greedy ours | True     |    258 |     101 |              232 |             338 |                107 |         5.23 |             65.7 | wind_drift (assigned) |
| UCS         | True     |    233 |      80 |             5491 |            5757 |                268 |       120.32 |            968   | traffic (3rd twist)   |
| A* ours     | True     |    233 |      80 |              490 |             595 |                113 |        72.2  |            335.8 | traffic (3rd twist)   |
| A* farthest | True     |    233 |      80 |             1079 |            1230 |                164 |        32.92 |            127.8 | traffic (3rd twist)   |
| A* nearest  | True     |    233 |      80 |             2519 |            2745 |                241 |        78.74 |            449.4 | traffic (3rd twist)   |
| Greedy ours | True     |    254 |      80 |              117 |             199 |                 83 |         2.62 |             26.5 | traffic (3rd twist)   |
| UCS         | True     |    194 |      90 |            37011 |           38713 |               1932 |      1445.35 |           5959.3 | rush_hour (optional)  |
| A* ours     | True     |    194 |      90 |             8214 |            9216 |               1174 |       525.64 |           1767   | rush_hour (optional)  |
| A* farthest | True     |    194 |      90 |            10340 |           11697 |               1563 |       564.16 |           2392.4 | rush_hour (optional)  |
| A* nearest  | True     |    194 |      90 |            18449 |           19998 |               1830 |      1034.43 |           3333   | rush_hour (optional)  |
| Greedy ours | True     |    261 |     101 |             1021 |            1410 |                390 |        34.44 |            254.9 | rush_hour (optional)  |
| A* ours     | True     |    258 |      84 |             2609 |            5933 |                977 |       189.74 |           1497.7 | fuel+wind+traffic     |
