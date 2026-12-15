<!-- Asjid Siddique (511847) | Ibrahim Masood (511880) -->
**Asjid Siddique (511847) | Ibrahim Masood (511880)**

| algorithm   | solved   |   cost |   moves |   nodes_expanded |   stored_states |   largest_frontier |   runtime_ms |   peak_memory_KB | twists                |
|:------------|:---------|-------:|--------:|-----------------:|----------------:|-------------------:|-------------:|-----------------:|:----------------------|
| UCS         | True     |    180 |     117 |            24130 |           24983 |                897 |       499.22 |           4318.2 | no twists             |
| A* ours     | True     |    180 |     117 |             2342 |            2719 |                429 |        76.37 |            631.3 | no twists             |
| A* farthest | True     |    180 |     117 |             6384 |            7112 |                788 |       184.75 |           1199.2 | no twists             |
| A* nearest  | True     |    180 |     117 |            15126 |           16084 |               1038 |       441.42 |           2570.1 | no twists             |
| Greedy ours | True     |    282 |     135 |              518 |             711 |                194 |        12.59 |            247.3 | no twists             |
| A* ours     | True     |    183 |     119 |             4430 |           12174 |               1613 |       223.64 |           3512.3 | fuel (assigned)       |
| A* farthest | True     |    183 |     119 |            12832 |           34431 |               2536 |       795.32 |           7975   | fuel (assigned)       |
| Greedy ours | True     |    308 |     155 |            14640 |           17713 |               3074 |       329.56 |           3458   | fuel (assigned)       |
| UCS         | True     |    216 |     115 |            24200 |           25087 |                950 |       439.05 |           4298.2 | wind_drift (assigned) |
| A* ours     | True     |    216 |     115 |             3772 |            4326 |                637 |       174.32 |           1208.4 | wind_drift (assigned) |
| A* farthest | True     |    216 |     115 |             7995 |            8797 |                891 |       235.97 |           1424.6 | wind_drift (assigned) |
| A* nearest  | True     |    216 |     115 |            16061 |           16956 |                996 |       461.07 |           2649.3 | wind_drift (assigned) |
| Greedy ours | True     |    324 |     135 |              518 |             711 |                194 |        10.99 |            101.7 | wind_drift (assigned) |
| UCS         | True     |    270 |     113 |            24720 |           25372 |                665 |       439.1  |           4297.6 | traffic (3rd twist)   |
| A* ours     | True     |    270 |     113 |             1078 |            1284 |                232 |       134.42 |            669.3 | traffic (3rd twist)   |
| A* farthest | True     |    270 |     113 |             7388 |            8033 |                718 |       207.92 |           1272.3 | traffic (3rd twist)   |
| A* nearest  | True     |    270 |     113 |            16116 |           16905 |                912 |       523.56 |           2647.4 | traffic (3rd twist)   |
| Greedy ours | True     |    382 |     137 |              340 |             501 |                162 |         7.46 |            156.6 | traffic (3rd twist)   |
| UCS         | True     |    210 |     115 |           144052 |          148808 |               5357 |      3865.06 |          22702.6 | rush_hour (optional)  |
| A* ours     | True     |    210 |     115 |            23404 |           26740 |               4018 |       736.16 |           6029.9 | rush_hour (optional)  |
| A* farthest | True     |    210 |     115 |            48727 |           53022 |               5338 |      1833.17 |          10290.6 | rush_hour (optional)  |
| A* nearest  | True     |    210 |     115 |            95993 |          101809 |               6883 |      3753.02 |          19394.4 | rush_hour (optional)  |
| Greedy ours | True     |    323 |     135 |             2711 |            3555 |                845 |        60.78 |            549.8 | rush_hour (optional)  |
| A* ours     | True     |    311 |     115 |             5940 |           14609 |               2111 |       265.11 |           3767.6 | fuel+wind+traffic     |
