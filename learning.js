(() => {
  'use strict';
  const root = document.getElementById('learning-chart');
  if (!root) return;

  // Lossless projection of best-training-time.json: [approximate transitions, episode, seconds].
  // The last entry marks the end of the episode log. The verified final counters below include partial episodes.
  const runs = {"QR-DQN":[[26031,67,135.95],[53179,103,93.55],[54848,104,83.05],[58970,107,81.4],[65832,112,78.8],[68951,114,77.1],[71916,116,74.7],[78310,120,73.55],[85331,125,72],[94890,132,70.2],[106394,140,68.9],[113305,145,67.2],[114645,146,67],[117399,148,66.4],[122737,152,64.65],[135232,161,64.2],[142974,167,61.45],[150516,173,58.45],[158524,180,56.55],[163204,184,54.95],[166634,187,54.65],[193025,210,54.1],[208694,224,53.6],[210896,226,52.7],[217669,232,52.6],[220888,235,52.4],[225144,239,51.8],[227126,241,51.35],[233058,247,50],[242508,256,49.45],[255066,268,49],[262154,275,48.5],[278890,291,48.25],[292988,305,48.1],[294909,307,46.45],[316179,329,46.3],[318033,331,46.2],[318940,332,45.95],[322695,336,45.9],[346382,361,45.35],[357671,373,44.808],[363196,379,44.35],[364077,380,44.05],[370318,387,43.25],[387473,406,43.15],[390967,410,42.35],[414859,437,41.65],[434731,460,41.3],[473388,505,40.35],[495248,531,40.15],[499198,536,40],[501750,539,39.5],[538970,585,38.9],[542166,589,38.5],[614920,721,38.45],[1084860,2174,37.75],[1143656,2248,37.7],[1153592,2261,37.55],[1183489,2300,37.5],[1192639,2312,37.2],[1195668,2316,37.15],[1240205,2374,36.808],[1295613,2447,36.35],[1347567,2516,36.05],[1403337,2589,35.9],[1420270,2612,35.85],[1463205,2670,35.7],[1623411,2917,35.35],[1788385,3137,35.3],[1797083,3149,35.1],[1890644,3279,35],[2087983,3553,34.9],[2163393,3658,34.85],[2336565,3901,34.8],[2411869,4007,34.7],[2551134,4204,34.65],[2666198,4366,34.55],[2760708,4500,34.5],[2773280,4518,34.45],[2801353,4558,34.4],[2987557,4821,34.25],[3172014,5085,34.2],[3540612,5613,34.15],[3575341,5663,34.1],[3843091,6048,34.05],[4211650,6578,34],[4823143,7460,33.95],[5252475,8082,33.9],[5450033,8367,33.85],[5644998,8648,33.75],[5645686,8649,33.7],[7167745,10847,33.7]],
    "IQN":[[55080,141,136.55],[58148,147,88.35],[60825,150,83.5],[64114,152,78.65],[72502,157,70.6],[73886,158,69.2],[75165,159,63.95],[79131,162,63.4],[89318,170,59.7],[95364,175,57.65],[105135,183,57.05],[108618,186,56.804],[109727,187,55.45],[117631,194,53.35],[148037,221,49],[155232,228,48.1],[160406,233,46.65],[180024,253,45.55],[198396,272,44.95],[248863,323,43.1],[269738,346,42.8],[273320,350,42.7],[275044,352,42.4],[294465,374,42.05],[297914,378,41.55],[302244,383,41.4],[403578,495,40.7],[432802,529,40.5],[436907,534,40.3],[437619,535,39.85],[522585,642,39.7],[578639,712,39.15],[581828,716,38.05],[1199612,2991,38],[1202695,2995,37.95],[1205030,2998,37.8],[1206551,3000,37.65],[1221445,3019,37.6],[1235878,3037,37.55],[1577007,3673,37.5],[1589543,3689,36.7],[1664016,3785,36.65],[1705336,3840,35.95],[1754241,3905,35.75],[1775331,3934,35.7],[1808267,3979,35.65],[1821457,3997,35.5],[1853265,4041,35.1],[1862615,4054,34.9],[2174932,4485,34.65],[2249656,4589,34.5],[2572580,5042,34.45],[2737903,5279,34.4],[3047091,5716,34.35],[3068917,5747,34.3],[3245412,5998,34.2],[4115328,7243,34.1],[4127890,7261,34.05],[5409197,9095,34],[5844182,9718,33.9],[6576449,10775,33.85],[6684041,10931,33.8],[7167416,11630,33.8]],
    "SAC":[[72353,57,130.2],[74221,58,93.4],[75562,59,67.05],[86218,66,53.9],[105937,81,53.55],[111344,86,53.05],[113464,88,51.95],[124006,98,51.15],[125013,99,50.35],[125958,100,49.45],[132981,107,47.5],[139836,114,47.1],[140732,115,44.805],[187342,164,44.8],[384229,361,44.65],[395876,374,44],[505801,493,43.75],[515090,503,43.7],[515957,504,43.35],[561421,553,43.05],[569454,562,42.75],[636687,638,42.7],[645396,648,42.6],[717357,730,42.55],[1155465,1230,42.45],[1177038,1255,42.2],[1315801,1416,42.1],[1349163,1455,41.9],[1358522,1466,41.6],[1539823,1679,41.45],[1576165,1722,41.4],[1624266,1779,41.3],[1664693,1827,41.25],[1787109,1972,41.2],[1907702,2116,40.9],[2187642,2450,40.803],[2502032,2827,40.75],[3877023,4478,40.7],[4082153,4726,40.4],[4536075,5279,40.35],[4594759,5351,40.25],[4960209,5799,40.15],[4965075,5805,40.1],[5784524,6806,40.05],[6032788,7112,40],[6198455,7317,39.95],[6237244,7365,39.8],[6241229,7370,39.75],[6429693,7604,39.7],[6564730,7772,39.6],[6818787,8089,39.55],[7001306,8317,39.5],[7169223,8527,39.5]],
    "Q":[[53961,123,126.15],[56290,124,116.45],[62828,127,108.55],[64942,128,105.7],[66990,129,102.4],[68833,130,92.15],[73534,133,89.15],[79465,137,84.95],[86313,141,82.55],[91333,144,79.35],[114686,158,77.3],[129175,167,77.05],[130679,168,75.2],[135354,171,74.85],[143154,176,74.05],[149287,180,72.6],[153873,183,72.55],[167753,193,71.2],[170633,195,70.5],[180765,202,70],[186464,206,69.05],[190679,209,68.2],[193442,211,68.1],[194797,212,67.75],[203130,218,66.55],[211408,224,66.35],[215525,227,66.2],[254568,255,66],[261274,260,65.25],[262551,261,63.85],[282324,276,63.65],[290115,282,61.35],[326298,310,61.3],[342931,323,60.5],[345405,325,60.1],[366662,342,59.1],[375158,349,59.05],[388549,360,58.6],[399277,369,58.4],[413848,381,58.3],[414996,382,57.4],[426850,392,57.05],[430331,395,56.85],[433802,398,55.9],[434914,399,55.6],[442932,406,55.4],[470438,430,54],[526999,480,53.1],[539101,491,51.65],[542307,494,51.5],[594750,543,51.3],[613798,561,50.95],[632620,579,50.65],[634665,581,50.35],[650233,596,49.45],[690250,635,48.75],[742216,686,48.65],[752401,696,48.45],[753353,697,47.6],[766011,710,47.45],[786409,731,47.15],[790243,735,46.55],[807003,752,46.4],[815499,761,46.25],[831525,778,46.1],[842957,790,45.85],[885253,834,45.6],[891836,841,45.55],[907310,857,45.45],[911920,862,45],[914695,865,43.95],[965156,920,43.5],[976748,933,43.3],[1037690,1001,43.1],[1045643,1010,42.95],[1060616,1027,42.85],[1066751,1034,42.3],[1154690,1135,42],[1174571,1158,41.75],[1250781,1246,41.3],[1328602,1337,40.95],[1365496,1380,40.85],[1422364,1447,40.804],[1433973,1461,40.55],[1474816,1509,40.45],[1568668,1621,40.3],[1575222,1629,40.2],[1645821,1714,40.15],[1649095,1718,40.1],[1660646,1732,40.05],[1665480,1738,39.8],[1667083,1740,39.5],[1739565,1829,39.2],[1752376,1845,39.15],[1756333,1850,38.808],[1878392,2001,38.65],[1892635,2019,38.6],[1924386,2059,38.25],[2050596,2219,38.15],[2106546,2291,37.95],[2171104,2374,37.9],[2198834,2410,37.8],[2249521,2476,37.75],[2254103,2482,37.65],[2333816,2585,37.55],[2356151,2614,37.5],[2382826,2649,37.3],[2497196,2799,37],[2636183,2979,36.9],[2659814,3010,36.75],[2908631,3338,36.7],[2968600,3418,36.65],[3002801,3464,36.5],[3017034,3483,36.35],[3162158,3676,36.15],[3173241,3691,36.1],[3417778,4019,36.05],[3442298,4052,35.95],[3445244,4056,35.9],[3602856,4270,35.8],[3630935,4308,35.75],[3639704,4320,35.7],[3748374,4468,35.6],[3754973,4477,35.55],[3980273,4782,35.35],[4047177,4875,35.2],[4282080,5199,35.05],[4320747,5253,34.95],[4831355,5961,34.9],[4854983,5994,34.85],[4902220,6060,34.8],[4905723,6065,34.7],[5103982,6342,34.65],[5191142,6463,34.5],[5923587,7493,34.35],[6258271,7966,34.1],[7168120,9249,34.1]],
    "FQF*":[[32460,82,146.75],[47335,107,130.5],[58033,111,128.4],[59597,112,78.2],[69142,118,75.95],[70622,119,74],[75340,122,70.65],[82572,127,66.1],[88982,132,63.35],[91478,134,60.7],[92675,135,59.85],[106467,147,58.95],[113826,153,58],[122621,161,57.806],[135296,172,54.9],[138950,176,52.6],[157233,194,52.4],[163569,200,50.45],[167603,204,49.05],[175665,212,47.5],[184561,221,46.55],[213688,251,46.5],[214615,252,46.35],[221360,259,45.8],[223197,261,44.9],[243618,283,44.45],[263049,304,44.2],[263914,305,43.25],[272824,315,43],[278910,322,42.7],[279747,323,41.85],[293541,339,41.75],[307314,355,40.1],[342354,395,39.85],[376148,435,39.6],[385117,446,39.1],[417344,485,38.9],[474317,555,38.85],[480972,563,38.45],[488839,573,38.2],[502178,590,37.8],[504508,593,37.75],[521857,615,37.3],[529672,625,37.25],[541697,640,37.2],[1485657,3069,37.15],[1499776,3123,36.2],[1501880,3126,36.15],[1698126,3387,35.85],[1763262,3474,35.75],[1846694,3587,35.1],[2089225,3950,34.95],[2145071,4028,34.75],[2246377,4170,34.7],[2333464,4292,34.6],[2477030,4495,34.55],[2535380,4579,34.5],[2770302,4909,34.45],[2806215,4960,34.4],[3048660,5298,34.3],[3502603,5939,34.15],[3792482,6352,34.05],[4440810,7278,34],[5096444,8218,33.95],[6335657,9999,33.9],[6807549,10681,33.85],[6861216,10759,33.8],[7168098,11203,33.8]],
    "REDQ":[[72453,86,106.15],[85096,94,103.8],[88177,96,90.95],[93393,99,84.5],[100109,103,81.9],[105995,107,80.25],[107531,108,76.8],[111438,111,73.35],[118269,116,70.55],[119664,117,69.75],[122452,119,67.8],[126888,122,64.55],[128151,123,63.15],[141386,133,59.7],[148847,139,59.5],[151272,141,59.3],[152456,142,59.2],[154868,144,58.85],[156032,145,58.2],[157766,147,57.5],[160070,149,56.75],[162388,151,56.4],[168698,157,55.85],[170990,159,54.3],[186530,173,53.3],[193366,179,52.9],[195543,181,52.05],[208697,193,51.1],[265716,244,49.15],[354565,329,49.1],[446594,417,48.7],[539299,507,48.55],[703270,668,48.35],[704232,669,48.1],[773819,738,47.5],[811043,775,47],[1573772,1547,46.9],[1771737,1750,46.8],[1881213,1862,46.15],[3461001,3501,45.75],[6318714,6500,45.4],[7168020,7398,45.4]],
    "TQC":[[68960,79,139.95],[71617,80,132.85],[74197,81,129],[78186,83,60.45],[79340,84,57.7],[98562,96,57.4],[99590,97,56.4],[100706,98,54.6],[101858,99,53.804],[102910,100,52.6],[104898,102,50.6],[128711,125,50.55],[131683,128,49.95],[132746,129,49],[136722,133,48.8],[144689,141,48.15],[148660,145,48],[153601,150,47.4],[155515,152,46.25],[209201,210,44.3],[219573,221,44.2],[234408,237,44],[250997,255,43.55],[291063,299,43.15],[321360,333,43.1],[409467,431,43],[421980,445,42.8],[422838,446,42.3],[451926,479,41.9],[532280,571,41.85],[759669,832,41.7],[937408,1039,41.35],[1379650,1559,41.25],[1414149,1600,41.2],[1483662,1683,41.1],[1507879,1712,41],[1613634,1838,40.9],[1628675,1856,40.75],[1756550,2010,40.7],[1871773,2149,40.65],[1903169,2187,40.25],[2034847,2347,40.2],[2300127,2670,40.15],[2615106,3056,39.95],[2691543,3150,39.75],[2763955,3239,39.7],[3056336,3600,39.5],[3190529,3767,39.45],[3196868,3775,39.35],[3474991,4123,39.3],[3500544,4155,39.25],[3721068,4432,39.15],[3998168,4781,39.1],[4020304,4809,38.8],[4414152,5307,38.75],[4453748,5357,38.65],[4790675,5787,38.5],[4893027,5918,38.45],[5124629,6215,38.3],[5288329,6426,38.2],[5770906,7050,38.15],[5881463,7194,38.1],[6122865,7507,38.05],[6163790,7560,38],[6625557,8159,37.95],[6694219,8248,37.85],[7168591,8865,37.85]],
    "DSAC":[[78663,41,144.2],[90385,45,142.1],[93118,46,136.65],[98300,48,125.05],[103414,50,122.1],[105744,51,116.5],[108038,52,114.7],[114833,55,103.4],[118987,57,102.9],[121003,58,100.8],[122802,59,89.95],[130095,63,86.7],[133667,65,86.55],[138858,68,83.95],[145786,72,83.3],[167884,85,81.85],[189777,98,81.8],[235698,125,76.45],[238815,127,76.3],[246506,132,75.35],[279679,154,74.15],[302644,168,72.25],[346395,197,71.65],[353833,202,71.45],[399381,233,71.25],[422406,249,71.15],[432648,256,68.35],[435376,258,67.6],[438115,260,66.7],[452208,270,66.6],[453562,271,65.7],[454847,272,64.25],[494125,302,64.1],[499351,306,63.75],[519304,321,63.7],[521875,323,63.2],[523135,324,63],[531934,331,62],[535664,334,60.7],[556924,351,58.6],[605413,391,58.1],[646307,425,57.85],[647433,426,56.3],[649698,428,55.8],[651764,430,51.95],[674828,451,51.8],[718292,502,51.4],[721601,505,50.55],[732886,516,50.05],[758891,543,46.2],[759811,544,46],[769567,555,45.8],[775053,560,45.35],[1014366,1184,44.4],[1017065,1187,43.65],[1018962,1190,42.45],[1022449,1194,42.4],[1037420,1211,41.75],[1047872,1223,40.65],[1121207,1310,40.15],[1232090,1440,39.4],[1234662,1444,39.15],[1254358,1468,39],[1302889,1521,38.4],[1316537,1538,38.35],[1320438,1543,37.9],[1530981,1805,37.8],[1648335,1955,37.7],[1720232,2048,37.65],[1848684,2215,37.35],[1903160,2289,37.25],[2098192,2554,37],[2227269,2723,36.95],[2240955,2741,36.9],[2572525,3174,36.6],[3588589,4527,36.55],[3625784,4577,36.5],[4466304,5709,36.45],[5035892,6476,36.4],[5536594,7154,36.35],[7169236,9341,36.35]],
    "PPO":[[147114,27,85.3],[222848,69,83.2],[259690,80,82.1],[261609,81,75.65],[265597,83,70.25],[286058,93,69.3],[292162,96,67.3],[310519,105,63.55],[326871,113,61.95],[396498,149,61.7],[435351,170,58.75],[457838,181,56.7],[535637,223,55.45],[551996,231,54.2],[623657,270,53.25],[658455,287,52.35],[805902,359,51.9],[820228,366,51.4],[832496,372,50.4],[838624,376,49.6],[845765,383,49.5],[846791,384,48.35],[849801,387,47.7],[857011,394,47.35],[887730,424,47.3],[896904,433,47.25],[898919,435,47.2],[908196,444,46.6],[909119,445,46.15],[951190,486,45.9],[963467,494,45.35],[964373,495,45.3],[1044308,552,45.15],[1317753,814,44.45],[1420144,914,44],[1430371,924,43.35],[1582861,1077,43.3],[1677063,1181,42.55],[1684304,1188,42.4],[1743692,1247,42.2],[1744530,1248,41.9],[1778500,1281,41.8],[1787580,1290,41.75],[1897280,1399,41.6],[1905461,1407,41.05],[2258560,1918,40.65],[2288412,1947,39.8],[3261203,2971,39.35],[3367690,3079,38.9],[3491378,3205,38.8],[3515918,3229,38.7],[3519233,3232,38.45],[3920640,3628,38.4],[3935758,3643,38.2],[3946033,3653,38],[3973874,3681,37.7],[4432625,4208,37.65],[4461296,4236,37.6],[4465389,4240,37.45],[4555499,4331,37.35],[5606122,5393,37.3],[5616361,5404,37.25],[5955057,5744,37.2],[6096385,5885,37.15],[6187749,5977,37.05],[6230756,6019,37],[6520272,6305,36.9],[6570721,6354,36.85],[6595296,6378,36.8],[6639060,6421,36.7],[6640349,6422,36.65],[6701788,6482,36.6],[6707929,6488,36.45],[6933206,6741,36.3],[6955733,6763,36.25],[7032240,6838,36.2],[7168000,6975,36.2]]};
  const counts=TM.finalTransitions;
  const names = ['IQN', 'QR-DQN', 'FQF*', 'Q', 'PPO', 'DSAC', 'TQC', 'SAC', 'REDQ'];
  const colors = ['#637b12','#23272c','#527891','#b65c24','#247f76','#816687','#ae5362','#a28026','#5960a2'];
  const color = name => colors[names.indexOf(name)];
  const requested = new URLSearchParams(location.search).get('runs')?.split(',') || [];
  const selected = new Set(names.filter(name => requested.includes(name)));
  if (!selected.size) ['PPO','SAC','QR-DQN'].forEach(name => selected.add(name));
  const pb = 35.20;
  const format = number => number.toLocaleString('en-US');
  const seconds = value => value.toFixed(2) + ' s';
  const compact = steps => (steps / 1e6).toFixed(2) + 'M';
  const records = Object.fromEntries(names.map(name => [name, runs[name].slice(0, -1)]));
  const milestones = Object.fromEntries(names.map(name => [name, [
    {label:'beat my best', target:pb},
    {label:'broke 34 s', target:34}
  ].map(event => ({...event, row:records[name].find(r => r[2] < event.target)}))
    .filter(event => event.row)]));

  root.innerHTML = `
    <div class="lc-summary phone-only">
      <div class="lc-series" aria-label="Visible agents"></div>
      <button class="compare-series" type="button" aria-haspopup="dialog"></button>
    </div>
    <div class="lc-tools">
      <strong>Best training lap</strong>
      <label class="lc-picker">Focus <select aria-label="Agent for training records"></select></label>
      <div class="lc-options" role="group" aria-label="Training period">
        <button type="button" data-start="0">Full run</button>
        <button type="button" data-start="1000000">After 1M<span class="desktop-only"> steps</span></button>
      </div>
    </div>
    <div class="lc-agents" role="group" aria-label="Choose training runs to compare"></div>
    <div class="lc-stage">
      <div class="lc-flags" role="group" aria-label="Jump to a training record"></div>
      <div class="lc-plot" tabindex="0" role="slider" aria-label="Best lap so far by training step" aria-describedby="lc-instruction">
        <svg aria-hidden="true"></svg>
      </div>
    </div>
    <div class="lc-hint" aria-hidden="true"></div>
    <div class="lc-meta">
      <span class="lc-key">My best 35.20 s</span>
      <span id="lc-instruction"><button class="hint" popovertarget="chart-help">Chart controls</button><span popover id="chart-help">Move the pointer, drag on a phone or use the arrow keys to read lap times. Drag a box or pinch to zoom. Select a record to locate it on the chart.</span></span>
    </div>
    <div class="record-source"><a download="trackmaniarl-training-records.csv">Training records (CSV)</a></div>`;

  const agents = root.querySelector('.lc-agents');
  const plot = root.querySelector('.lc-plot');
  const svg = plot.querySelector('svg');
  const tip = root.querySelector('.lc-hint');
  const key = root.querySelector('.lc-key');
  const ranges = root.querySelectorAll('button[data-start]');
  const flags = root.querySelector('.lc-flags');
  const focusPicker = root.querySelector('.lc-picker select');
  for(const name of names) runs[name].at(-1)[0]=counts[name];
  const csv = ['agent,approximate_steps,episode,best_seconds,event'];
  for (const name of names) {
    runs[name].forEach((row, i, data) => csv.push([name, ...row, i === data.length - 1 ? 'end' : 'record'].join(',')));
  }
  root.querySelector('a').href = URL.createObjectURL(new Blob([csv.join('\r\n')], {type:'text/csv;charset=utf-8'}));

  const timeline=document.querySelector('#milestones .record-timeline');
  const recordsTitle=document.querySelector('#milestones summary');
  function renderRecords(name){
    if(timeline.dataset.agent===name)return;
    const log=records[name];
    const atMillion=log.findLast(row=>row[0]<=1e6);
    const threshold=target=>milestones[name].find(event=>event.target===target)?.row;
    const stages=[
      ['First finish',log[0]],
      ['At 1M steps',atMillion && [1e6,atMillion[1],atMillion[2]]],
      ['Beat my best',threshold(pb)],
      ['Under 34 s',threshold(34)],
      ['Training best',log.at(-1)]
    ];
    const recordsLabel='Training records for '+name;
    timeline.dataset.agent=name;
    timeline.setAttribute('aria-label',recordsLabel);
    recordsTitle.textContent=recordsLabel;
    timeline.replaceChildren(...stages.filter(([,row])=>row).map(([label,row],i)=>{
      const b=document.createElement('button');
      b.type='button';
      const [steps,episode,time]=row;
      b.innerHTML='<span>'+label+'</span><b>'+seconds(time)+'</b><small>'+(i<=1?'Attempt '+format(episode):'≈ '+format(steps)+' steps')+'</small>';
      b.dataset.mark=steps;
      b.title=(i===1?'Best lap at one million steps. ':'')+name+' on attempt '+format(episode);
      b.onclick=()=>{
        start=steps<1e6?0:1e6;
        zoom.clear();draw();saveRuns();show(points.indexOf(steps));
        root.scrollIntoView({block:'nearest'});
      };
      return b;
    }));
  }
  let start = viewState.read('start',[1e6,0]), focusName = viewState.read('focus',[...selected]);
  function saveRuns() {
    viewState.save('learning-chart',{runs:[...selected].join(','),focus:focusName,start});
  }
  let points, position, x, y, width, cursor, markers;

  const zoom=plotZoom(plot,svg,keep=>draw(!keep));
  root.querySelector('.lc-stage').before(zoom.controls);
  agents.innerHTML = names.map(name =>
    `<button type="button" style="--series:${color(name)}">${name}</button>`
  ).join('') + '<button type="button" class="isolate"></button><button type="button">Show all</button>';
  Array.from(agents.children).forEach((button, i) => button.onclick = () => {
    if(i===names.length){selected.clear();selected.add(focusName)}
    else if(i>names.length) names.forEach(name=>selected.add(name));
    else if (!selected.has(names[i])) {selected.add(names[i]);focusName=names[i]}
    else if (selected.size > 1) selected.delete(names[i]);
    draw();saveRuns();
  });

  const compare=root.querySelector('.compare-series'),legend=root.querySelector('.lc-series');
  const sheet=document.createElement('dialog');
  sheet.className='agent-sheet';sheet.setAttribute('aria-labelledby','compareTitle');
  sheet.innerHTML=`
    <div class="sheet-top"><h3 id="compareTitle">Compare agents</h3><button class="dismiss" aria-label="Close selection">×</button></div>
    <div class="sheet-content">
      <label class="sheet-focus">Focus <select aria-label="Agent for training records"></select></label>
      <div class="check-list">${names.map((name,i)=>`<label><i style="background:${color(name)}"></i>${name}<input type="checkbox" value="${name}" /></label>`).join('')}</div>
    </div>
    <div class="sheet-actions"><button class="pick-all">Select all</button><button class="pick-one">Focus only</button><button class="apply"></button></div>`;
  document.body.append(sheet);
  const checks=Array.from(sheet.querySelectorAll('input'));
  const focus=sheet.querySelector('select'),apply=sheet.querySelector('.apply');
  function refreshSheet(preferred){
    const checked=checks.filter(c=>c.checked).map(c=>c.value);
    const current=preferred||focus.value;
    focus.replaceChildren(...checked.map(name=>new Option(name,name)));
    if(checked.includes(current))focus.value=current;
    apply.textContent='Show agents';
    focus.disabled=apply.disabled=checked.length===0;
    sheet.querySelector('.pick-one').disabled=checked.length<2;
    sheet.querySelector('.pick-all').disabled=checked.length===names.length;
  }
  compare.onclick=()=>{
    checks.forEach(c=>c.checked=selected.has(c.value));
    refreshSheet(focusName);sheet.showModal();sheet.querySelector('.sheet-content').scrollTop=0;
  };
  checks.forEach(c=>c.onchange=()=>refreshSheet(c.checked?c.value:null));
  sheet.querySelector('.dismiss').onclick=()=>sheet.close();
  sheet.onclick=e=>{if(e.target===sheet&&e.clientY<sheet.getBoundingClientRect().top)sheet.close()};
  sheet.querySelector('.pick-all').onclick=()=>{checks.forEach(c=>c.checked=true);refreshSheet()};
  sheet.querySelector('.pick-one').onclick=()=>{checks.forEach(c=>c.checked=c.value===focus.value);refreshSheet()};
  apply.onclick=()=>{
    selected.clear();checks.forEach(c=>{if(c.checked)selected.add(c.value)});
    focusName=focus.value;sheet.close();draw();saveRuns();
  };
  phoneLayout.addEventListener('change',()=>sheet.close());
  function configure(active) {
    Array.from(agents.children).forEach((button, i) => {
      if (i >= names.length) button.disabled=i===names.length?selected.size===1:selected.size===names.length;
      else {
        button.setAttribute('aria-pressed', selected.has(names[i]));
        button.setAttribute('aria-disabled', selected.size === 1 && selected.has(names[i]));
      }
    });
    const eligible = active;
    if (!eligible.includes(focusName)) focusName = eligible[0];
    renderRecords(focusName);
    agents.querySelector('.isolate').textContent='Only '+focusName;
    compare.textContent='Compare';
    legend.innerHTML=(active.length>3?[focusName]:active).map(n=>'<span><i style="background:'+color(n)+'"></i>'+n+'</span>').join('')+
      (active.length>3?'<span>+'+(active.length-1)+'</span>':'');
    focusPicker.replaceChildren(...eligible.map(name => new Option(name, name)));
    if (focusName) focusPicker.value = focusName;
    ranges.forEach(b => b.setAttribute('aria-pressed', Number(b.dataset.start) === start));
  }

  function show(index) {
    position = Math.max(0, Math.min(points.length - 1, index));
    const steps = points[position];
    for(const b of timeline.children)b.setAttribute('aria-pressed',String(Number(b.dataset.mark)===steps));
    cursor.setAttribute('x1', x(steps));
    cursor.setAttribute('x2', x(steps));
    const event = milestones[focusName]?.find(m => m.row[0] === steps);
    for (const button of flags.children) {
      button.setAttribute('aria-pressed', Number(button.dataset.step) === steps);
    }
    const label = ['≈ ' + format(steps) + ' steps'];
    if (event && !root.closest('.chart-room')) label.push(focusName + ' Episode ' + format(event.row[1]));
    const rows = [];
    markers.forEach(dot => {
      const name = dot.dataset.name;
      const record = records[name].findLast(row => row[0] <= steps);
      dot.style.display = record ? '' : 'none';
      if (record) {
        dot.setAttribute('x', x(Math.min(steps, runs[name].at(-1)[0])));
        dot.setAttribute('y', y(record[2]));
        if (selected.size === 1 && !event && !root.closest('.chart-room')) label.push('Episode ' + format(record[1]));
      }
      rows.push(`<div><i style="background:${color(name)}"></i>${name}<em>${record ? seconds(record[2]) : 'No finish'}</em></div>`);
    });
    tip.innerHTML = '<strong>' + label.join(', ') + '</strong>' + rows.join('');
    plot.setAttribute('aria-valuenow', position + 1);
    plot.setAttribute('aria-valuetext', tip.innerText);
  }

  // Keep the labels outside the data area, even when nine series span 100+ seconds.
  function annotate(events) {
    flags.replaceChildren();
    let guides = '', rings = '';
    const buttonWidth = Math.min(174, (width - 10) / 2);
    events.forEach(({label, target, row}, i) => {
      const [steps, episode, time] = row;
      const px = x(steps), py = y(time);
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.step = steps;
      button.style.width = buttonWidth + 'px';
      const min = i ? width / 2 + 5 : 0;
      const max = events.length === 2 && !i ? width / 2 - 5 : width;
      const center = Math.max(min + buttonWidth/2, Math.min(px, max - buttonWidth/2));
      button.style.left = (center - buttonWidth / 2) + 'px';
      button.innerHTML = `<strong>${focusName} ${label}</strong><span>${seconds(time)} at ${compact(steps)}</span>`;
      button.setAttribute('aria-label', `${focusName} first broke ${seconds(target)} on episode ${format(episode)} with a lap of ${seconds(time)}. Show records at about ${format(steps)} steps.`);
      button.onclick = () => show(points.indexOf(steps));
      flags.append(button);
      const ink = color(focusName);
      guides += `<path d="M${center} 48L${px} 63V${py}" stroke="${ink}" stroke-opacity=".5" stroke-width="1.3" fill="none"/>`;
      rings += `<rect x="${px-6}" y="${py-6}" width="12" height="12" fill="white" stroke="${ink}" stroke-width="2.4"/>
        <rect x="${px-3}" y="${py-3}" width="6" height="6" fill="${ink}"/>`;
    });
    return {guides, rings};
  }

  function draw(reset = true) {
    width = plot.clientWidth;
    if (!width) return;
    const active = names.filter(name => selected.has(name));
    configure(active);
    let events = root.closest('.chart-room')&&innerWidth>innerHeight?[]:milestones[focusName] || [];
    const narrow = width < 600;
    const left = narrow ? 48 : 58, right = width - 13, top = events.length ? 66 : 14;
    const room=root.closest('.chart-room');
    const horizontal=room&&innerWidth>innerHeight;
    const columns=width<313?1:width<600?2:3;
    const linesNeeded=horizontal?Math.ceil((active.length*140+190)/width):Math.ceil(active.length/columns)+1;
    const height=room ? viewerHeight(plot,linesNeeded*25,horizontal?10:24) : (narrow ? 352 : Math.min(450, Math.max(370, width * .39)));
    const bottom = height - 58;

    const end = Math.max(...active.map(name => runs[name].at(-1)[0]));
    const lines = active.map(name => {
      const log = records[name];
      return log.slice(Math.max(0, log.findLastIndex(row => row[0] <= start)));
    });
    points = [...new Set(lines.flat().map(row => Math.max(start, row[0])))].sort((a,b) => a-b);
    const slowest = Math.max(...lines.map(line => line[0][2]));
    const fastest = Math.min(...lines.map(line => line.at(-1)[2]));
    const interval = [.25,.5,1,2,2.5,5,10,20,25,30].find(v => (slowest - fastest) / v <= 5.5);
    let low = Math.floor((fastest - .08 * interval) / interval) * interval;
    let high = Math.ceil((slowest + .08 * interval) / interval) * interval;
    const win=zoom.frame({left,right,top,bottom,xmin:start,xmax:end,ymin:low,ymax:high},active.join()+start);
    const {xmin,xmax,zoomed}=win;
    const stepLabel=s=>{
      if(!zoomed)return s?s/1e6+'M':0;
      if(!phoneLayout.matches)return Math.round(s).toLocaleString('en-US');
      const span=xmax-xmin;
      return span>=30000?+(s/1e6).toFixed(span>=300000?2:3)+'M':Math.round(s).toLocaleString('en-US');
    };
    low=win.ymin;high=win.ymax;
    if(zoomed){
      events=events.filter(({row:r})=>r[0]>=xmin&&r[0]<=xmax&&r[2]>=low&&r[2]<=high);
      points=[Math.ceil(xmin),...points.filter(v=>v>Math.ceil(xmin)&&v<Math.floor(xmax)),Math.floor(xmax)];
    }
    x = s => left + (s - xmin) / (xmax - xmin) * (right - left);
    y = t => top + (high - t) / (high - low) * (bottom - top);
    svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
    let graphics = '';
    for (const t of (zoomed?zoomTicks(low,high):Array.from({length:Math.round((high-low)/interval)+1},(_,i)=>low+i*interval))) {
      graphics += `<path d="M${left} ${y(t)}H${right}" fill="none" stroke="#e0e2e4"/>
        <text x="${left-9}" y="${y(t)+5}" text-anchor="end" ${zoomed&&String(t).length>4&&narrow?'font-size="11"':''}>${t} s</text>`;
    }
    const inc = narrow ? 2e6 : 1e6;
    for (const s of (zoomed?zoomTicks(xmin,xmax,narrow?(xmax-xmin<30000?2:3):7):Array.from({length:Math.floor((end-start)/inc)+1},(_,i)=>start+i*inc))) {
      graphics += `<text x="${x(s)}" y="${bottom+25}" text-anchor="${zoomed&&x(s)>right-35?'end':'middle'}">${stepLabel(s)}</text>`;
    }
    graphics += `<text x="${right}" y="${height-4}" text-anchor="end">Training steps</text>`;
    key.hidden = pb < low || pb > high;
    if (!key.hidden) graphics += `<path d="M${left} ${y(pb)}H${right}" stroke="#969b9f" stroke-width="1.5"/>`;

    const {guides, rings} = annotate(events);
    graphics += guides + win.defs + '<g '+win.clip+'>';
    lines.forEach((line, i) => {
      const name = active[i];
      const path = line.map(([step,,t], j) =>
        (j ? 'H' : 'M') + x(Math.max(start,step)).toFixed(2) + (j ? 'V' : ' ') + y(t).toFixed(2)
      ).join('') + 'H' + x(runs[name].at(-1)[0]);
      graphics += `<path d="${path}" fill="none" stroke="${color(name)}" stroke-width="${active.length > 4 ? 2 : 2.6}" stroke-linejoin="round"/>`;
    });
    svg.innerHTML = graphics + rings +
      `<line y1="${top}" y2="${bottom}" stroke="#17191c" stroke-opacity=".43"/>` +
      active.map(name => `<rect data-name="${name}" width="9" height="9" transform="translate(-4.5 -4.5)" stroke="white" stroke-width="1.6" fill="${color(name)}"/>`).join('') + '</g>';
    cursor = svg.querySelector('line');
    markers = svg.querySelectorAll('[data-name]');
    plot.setAttribute('aria-valuemin', 1);
    plot.setAttribute('aria-valuemax', points.length);
    show(reset || position === undefined ? points.length - 1 : position);
  }

  function inspect(event) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const scale = width / rect.width;
    const px = (event.clientX - rect.left) * scale, py = (event.clientY - rect.top) * scale;
    const radius = event.pointerType === 'touch' ? 16 : 8;
    const hit = milestones[focusName]?.find(({row}) => Math.hypot(px - x(row[0]), py - y(row[2])) < radius);
    const index = hit ? points.indexOf(hit.row[0]) : points.findLastIndex(steps => x(steps) <= px + .25);
    if (Math.max(0, index) !== position) show(index);
  }
  plot.addEventListener('pointerdown', event => {
    plot.setPointerCapture(event.pointerId);
    inspect(event);
  });
  plot.addEventListener('pointermove', inspect);
  plot.addEventListener('keydown', event => {
    const target = {ArrowRight:position+1, ArrowUp:position+1, ArrowLeft:position-1, ArrowDown:position-1, Home:0, End:points.length-1, PageUp:position+5, PageDown:position-5}[event.key];
    if (target === undefined) return;
    event.preventDefault();
    show(target);
  });
  ranges.forEach(button => button.addEventListener('click', () => {
    start = +button.dataset.start;
    draw();saveRuns();
  }));
  focusPicker.onchange = () => {
    focusName = focusPicker.value;
    draw(false);saveRuns();
  };
  draw();
  new ResizeObserver(() => { if (plot.clientWidth !== width) draw(false) }).observe(plot);
})();
