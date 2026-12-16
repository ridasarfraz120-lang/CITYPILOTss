<!-- Asjid Siddique (511847) | Ibrahim Masood (511880) -->
**Asjid Siddique (511847) | Ibrahim Masood (511880)**

| algorithm   | solved   |   cost |   moves |   nodes_expanded |   stored_states |   largest_frontier |   runtime_ms |   peak_memory_KB | twists                |
|:------------|:---------|-------:|--------:|-----------------:|----------------:|-------------------:|-------------:|-----------------:|:----------------------|
| UCS         | True     |    165 |      86 |             6549 |            6820 |                313 |       109.17 |            988.4 | no twists             |
| A* ours     | True     |    165 |      86 |             1174 |            1344 |                180 |        31.17 |            207.9 | no twists             |
| A* farthest | True     |    165 |      86 |             1537 |            1720 |                204 |       121.32 |            243   | no twists             |
| A* nearest  | True     |    165 |      86 |             3064 |            3319 |                279 |        78.86 |            492.6 | no twists             |
| Greedy ours | True     |    225 |     101 |              232 |             338 |                107 |         4.52 |            137.8 | no twists             |
| A* ours     | True     |    165 |      86 |             2537 |            6336 |                666 |       121.01 |           1672.9 | fuel (assigned)       |
| A* farthest | True     |    165 |      86 |             3340 |            8319 |                965 |       176.47 |           1757   | fuel (assigned)       |
| Greedy ours | True     |    225 |     101 |            35633 |           43647 |               8015 |      1088.22 |           9956.1 | fuel (assigned)       |
| UCS         | True     |    190 |      86 |             6605 |            6866 |                295 |       111.39 |            985.1 | wind_drift (assigned) |
| A* ours     | True     |    190 |      86 |             1444 |            1618 |                185 |        41.49 |            309.3 | wind_drift (assigned) |
| A* farthest | True     |    190 |      86 |             1916 |            2166 |                264 |        52.09 |            244.8 | wind_drift (assigned) |
| A* nearest  | True     |    190 |      86 |             3331 |            3645 |                336 |        84.69 |            517.6 | wind_drift (assigned) |
| Greedy ours | True     |    258 |     101 |              232 |             338 |                107 |         4.43 |             65.7 | wind_drift (assigned) |
| UCS         | True     |    233 |      80 |             5491 |            5757 |                268 |        97.95 |            968   | traffic (3rd twist)   |
| A* ours     | True     |    233 |      80 |              490 |             595 |                113 |        60.82 |            335.8 | traffic (3rd twist)   |
| A* farthest | True     |    233 |      80 |             1079 |            1230 |                164 |        27.18 |            127.8 | traffic (3rd twist)   |
| A* nearest  | True     |    233 |      80 |             2519 |            2745 |                241 |        66.34 |            449.4 | traffic (3rd twist)   |
| Greedy ours | True     |    254 |      80 |              117 |             199 |                 83 |         2.13 |             26.5 | traffic (3rd twist)   |
| UCS         | True     |    194 |      90 |            37011 |           38713 |               1932 |       874.34 |           5959.3 | rush_hour (optional)  |
| A* ours     | True     |    194 |      90 |             8214 |            9216 |               1174 |       326.4  |           1745.7 | rush_hour (optional)  |
| A* farthest | True     |    194 |      90 |            10340 |           11697 |               1563 |       339.84 |           2392.4 | rush_hour (optional)  |
| A* nearest  | True     |    194 |      90 |            18449 |           19998 |               1830 |       616.79 |           3333   | rush_hour (optional)  |
| Greedy ours | True     |    261 |     101 |             1021 |            1410 |                390 |        20.53 |            254.9 | rush_hour (optional)  |
| A* ours     | True     |    258 |      84 |             2609 |            5933 |                977 |       106.28 |           1497.7 | fuel+wind+traffic     |
