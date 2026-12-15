<!-- Asjid Siddique (511847) | Ibrahim Masood (511880) -->
**Asjid Siddique (511847) | Ibrahim Masood (511880)**

| algorithm   | solved   |   cost |   moves |   nodes_expanded |   stored_states |   largest_frontier |   runtime_ms |   peak_memory_KB | twists                |
|:------------|:---------|-------:|--------:|-----------------:|----------------:|-------------------:|-------------:|-----------------:|:----------------------|
| UCS         | True     |    165 |      86 |             6549 |            6820 |                313 |       153.65 |            988.7 | no twists             |
| A* ours     | True     |    165 |      86 |             1174 |            1344 |                180 |        37.98 |            283.9 | no twists             |
| A* farthest | True     |    165 |      86 |             1537 |            1720 |                204 |        65.28 |            208   | no twists             |
| A* nearest  | True     |    165 |      86 |             3064 |            3319 |                279 |       134.61 |            473.4 | no twists             |
| Greedy ours | True     |    225 |     101 |              232 |             338 |                107 |         7.4  |            137.7 | no twists             |
| A* ours     | True     |    165 |      86 |             2537 |            6336 |                666 |       145.08 |           1672.9 | fuel (assigned)       |
| A* farthest | True     |    165 |      86 |             3340 |            8319 |                965 |       170    |           1757   | fuel (assigned)       |
| Greedy ours | True     |    225 |     101 |            35633 |           43647 |               8015 |      1526.66 |           9956.1 | fuel (assigned)       |
| UCS         | True     |    190 |      86 |             6605 |            6866 |                295 |       194.09 |            985.1 | wind_drift (assigned) |
| A* ours     | True     |    190 |      86 |             1444 |            1618 |                185 |        68.41 |            309.3 | wind_drift (assigned) |
| A* farthest | True     |    190 |      86 |             1916 |            2166 |                264 |        82.8  |            244.8 | wind_drift (assigned) |
| A* nearest  | True     |    190 |      86 |             3331 |            3645 |                336 |       146.37 |            517.6 | wind_drift (assigned) |
| Greedy ours | True     |    258 |     101 |              232 |             338 |                107 |         7.1  |             65.7 | wind_drift (assigned) |
| UCS         | True     |    233 |      80 |             5491 |            5757 |                268 |       157.43 |            968   | traffic (3rd twist)   |
| A* ours     | True     |    233 |      80 |              490 |             595 |                113 |       100.24 |            335.8 | traffic (3rd twist)   |
| A* farthest | True     |    233 |      80 |             1079 |            1230 |                164 |        48.73 |            127.8 | traffic (3rd twist)   |
| A* nearest  | True     |    233 |      80 |             2519 |            2745 |                241 |       111.64 |            449.4 | traffic (3rd twist)   |
| Greedy ours | True     |    254 |      80 |              117 |             199 |                 83 |         3.76 |             26.5 | traffic (3rd twist)   |
| UCS         | True     |    194 |      90 |            37011 |           38713 |               1932 |      1285.6  |           5959.3 | rush_hour (optional)  |
| A* ours     | True     |    194 |      90 |             8214 |            9216 |               1174 |       376.73 |           1767   | rush_hour (optional)  |
| A* farthest | True     |    194 |      90 |            10340 |           11697 |               1563 |       328.13 |           2392.4 | rush_hour (optional)  |
| A* nearest  | True     |    194 |      90 |            18449 |           19998 |               1830 |       610.02 |           3333   | rush_hour (optional)  |
| Greedy ours | True     |    261 |     101 |             1021 |            1410 |                390 |        21.13 |            254.9 | rush_hour (optional)  |
| A* ours     | True     |    258 |      84 |             2609 |            5933 |                977 |       106.68 |           1497.7 | fuel+wind+traffic     |
