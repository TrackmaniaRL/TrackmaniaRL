(() => {
  'use strict';
  const root = document.getElementById('loss-chart');
  if (!root) return;
  const panel = root.closest('details');
  const source = new URL('assets/diagnostics-data.js', document.currentScript.src);
  const names = ['IQN', 'QR-DQN', 'FQF*', 'Q', 'PPO', 'DSAC', 'TQC', 'SAC', 'REDQ'];
  const objective = key => ({
    actor:'Actor', policy:'Policy', fraction:'Fraction', critic:'Critic',
    entropy:'Temperature', alpha:'Temperature', value:'Value'
  })[key.split(/[\/_]/).at(-1)];
  const descriptions = {
    Value:'For each action, Q predicts a single expected return. IQN, QR-DQN and FQF* estimate a distribution of possible returns.',
    Actor:'The actor learns to choose controls that balance high expected returns with variety in its actions.',
    Critic:'Critic loss measures how closely the predicted returns match the training targets.',
    Temperature:'Temperature controls how much the actor values variety in its actions (policy entropy). The loss used to tune it can be negative.',
    Policy:'PPO compares how likely an action is under the new and old policies. Clipping that ratio limits the incentive to make large changes.',
    Fraction:'FQF* learns where to place the boundaries between quantile intervals. It uses this loss to adjust them.'
  };
  const notes = {
    IQN:'I resumed IQN twice and verified the first restart at update 1,220,000. The replay buffer may have changed.',
    'QR-DQN':'I trained QR-DQN in one run and saved the final checkpoint at update 1,789,517.',
    SAC:'At each restart, I trimmed the previous segment to the checkpoint I used. The replay buffer and sampler may have changed on restart.',
    DSAC:'Discrete SAC used seed 17. I saved the last checkpoint at update 1,789,809.',
    TQC:'I could trace each restart to a saved checkpoint except the one marked in brown.',
    REDQ:'REDQ used seed 17. The actor updated every 20 critic steps. I excluded the zero placeholders between updates from its loss curve.',
    PPO:'PPO resumed from a saved checkpoint. Each update on the horizontal axis covers one rollout.'
  };
  let requested = false;
  function load() {
    if (requested || (panel && !panel.open)) return;
    requested = true;
    root.setAttribute('aria-busy','true');
    root.innerHTML = '<div role="status" class="loss-loading" aria-label="Loading training loss"><div></div><div></div><div></div></div>';
    const script = document.createElement('script');
    script.src = source.href;
    script.onload = () => {root.removeAttribute('aria-busy');mount(window.TrackmaniaLoss)};
    script.onerror = () => {
      root.removeAttribute('aria-busy');
      root.textContent = 'Couldn’t load the training data. Close and reopen this section to try again.';
      requested = false;
      script.remove();
    };
    document.head.appendChild(script);
  }
  panel?.addEventListener('toggle', load);
  load();

  function mount(data) {
    root.innerHTML = `
      <div class="dg-tools">
        <label>Agent <select class="dg-name" aria-label="Agent for training loss">${names.map(n=>'<option>'+n+'</option>').join('')}</select></label>
        <label>Objective <select class="dg-obj" aria-label="Loss objective"></select></label>
        <label>Smoothing <input type="range" min="0" max="0.99" value="0.8" step="0.01" aria-label="Loss smoothing"><output aria-hidden="true">0.80</output></label>
      </div>
      <p class="dg-blurb"></p>
      <div class="dg-canvas" tabindex="0" role="slider" aria-label="Inspect loss samples" aria-describedby="dg-hint">
        <svg aria-hidden="true"></svg>
      </div>
      <div class="dg-read"><span>Update <b></b></span><span>Raw <b></b></span><span>Smoothed <b></b></span></div>
      <p class="dg-legend"></p>
      <p id="dg-hint"><button class="hint" popovertarget="loss-help">Chart controls</button><span popover id="loss-help">Use the arrow keys or drag to inspect samples. Set smoothing to zero for the raw loss.</span></p>
      <div class="loss-source"><p class="dg-provenance"></p><a>Loss history (CSV)</a></div>`;
    const get = selector => root.querySelector(selector);
    const agent = get('.dg-name'), metric = get('.dg-obj'), smoothing = get('input');
    const plot = get('.dg-canvas'), svg = get('svg'), download = get('a');
    const values = root.querySelectorAll('.dg-read b');
    const fmt = number => String(Number(number.toPrecision(6)));
    let samples, boundaries, cursor, marker, index, width, x, y, exportURL;

    const zoom=plotZoom(plot,svg,()=>draw());
    let minIndex=0,maxIndex=0;
    function chooseAgent(restore=false) {
      const keys = Object.keys(data[agent.value]);
      metric.innerHTML = keys.map(k=>'<option value="'+k+'">'+objective(k)+'</option>').join('');
      if(restore) metric.value=viewState.read('metric',keys);
      chooseMetric();
    }

    function chooseMetric() {
      const name = agent.value, key = metric.value;
      const segments = data[name][key], type = objective(key);
      samples = [];
      boundaries = [];
      const csv = ['agent,metric,learner_update,raw_loss,segment,boundary_before'];
      segments.forEach(([boundary,points], i) => {
        if (boundary === 'unverified') boundaries.push(points[0][0]);
        for (const [j,[step,value]] of points.entries()) {
          samples.push({step,value});
          csv.push([name,key,step,value,i+1,j === 0 ? boundary : ''].join(','));
        }
      });
      if (exportURL) URL.revokeObjectURL(exportURL);
      exportURL = URL.createObjectURL(new Blob([csv.join('\r\n')], {type:'text/csv;charset=utf-8'}));
      download.href = exportURL;
      download.download = name.replace('*','') + '-' + type + '-loss.csv';
      get('.dg-blurb').textContent = name === 'PPO' && type === 'Value'
        ? 'PPO predicts the return from each state in a rollout. Value loss measures the error in those predictions.'
        : descriptions[type];
      get('.dg-provenance').textContent = name + ' logged ' + samples.length.toLocaleString('en-US') + ' samples across ' +
        segments.length + (segments.length === 1 ? ' segment. ' : ' segments. ') + (notes[name] || '');
      index = samples.length - 1;
      plot.setAttribute('aria-valuemin', 1);
      plot.setAttribute('aria-valuemax', samples.length);
      plot.setAttribute('aria-label', name + ' ' + type + ' loss');
      smooth();
    }

    function smooth() {
      const weight = Number(smoothing.value);
      get('output').value = weight.toFixed(2);
      let avg = samples[0].value;
      samples.forEach((s,i) => {
        if (i) avg = weight*avg + (1-weight)*s.value;
        s.avg = avg;
      });
      draw();
    }
    function inspect(i) {
      index = Math.max(minIndex, Math.min(i,maxIndex));
      const {step,value,avg} = samples[index];
      const px = x(step);
      cursor.setAttribute('x1',px);
      cursor.setAttribute('x2',px);
      marker.setAttribute('x',px);
      marker.setAttribute('y',y(avg));
      values[0].textContent = step.toLocaleString('en-US');
      values[1].textContent = fmt(value);
      values[2].textContent = fmt(avg);
      plot.setAttribute('aria-valuenow', index+1);
      plot.setAttribute('aria-valuetext', 'Update ' + step + ', raw ' + fmt(value) + ', smoothed ' + fmt(avg));
    }
    function draw() {
      width = plot.clientWidth;
      if (!width) return;
      const narrow = width < 600, height = root.closest('.chart-room') ? viewerHeight(plot,Math.max(get('.dg-read').offsetHeight,narrow?67:36),16) : narrow ? 280 : 355;
      const left = narrow ? 63 : 84, right = width - 18, top = 14, bottom = height - 55;
      const signed = samples.some(s=>s.avg<=0);
      const transform = v => signed ? Math.sign(v)*Math.log10(1+Math.abs(v)/.01) : Math.log10(v);
      const inverse = v => signed ? Math.sign(v)*.01*(10**Math.abs(v)-1) : 10**v;
      const log = samples.map(s=>transform(s.avg));
      const min = Math.min(...log), max = Math.max(...log), pad = (max-min)*.07 || .1;
      const win=zoom.frame({left,right,top,bottom,xmin:0,xmax:samples.at(-1).step,ymin:min-pad,ymax:max+pad},[agent.value,metric.value,smoothing.value].join());
      const {ymax:hi,ymin:lo,xmax:last,xmin:first}=win;
      minIndex=Math.max(0,samples.findIndex(s=>s.step>=first));
      maxIndex=Math.max(minIndex,samples.findLastIndex(s=>s.step<=last));
      x = v => left + (v-first)/(last-first)*(right-left);
      y = v => top + (hi-transform(v))/(hi-lo)*(bottom-top);
      const precision = Math.min(7, Math.max(3, Math.ceil(-Math.log10(hi-lo))+2));
      let body = '';
      for (let i=0;i<5;i++) {
        const val = inverse(lo+(hi-lo)*i/4), py = bottom - (bottom-top)*i/4;
        const label = String(Number(val.toPrecision(precision)));
        body += `<path d="M${left} ${py}H${right}" stroke="#e0e2e4"/><text x="${left-7}" y="${py+4}" text-anchor="end" ${label.length>7?'textLength="'+(left-11)+'" lengthAdjust="spacingAndGlyphs"':''}>${label}</text>`;
      }
      const inc = last > 10000 ? (narrow ? 500000 : 250000) : (narrow ? 1000 : 500);
      for(const v of (win.zoomed?zoomTicks(first,last,narrow?3:6):Array.from({length:Math.floor(last/inc)+1},(_,i)=>i*inc))) {
        const label = win.zoomed?Math.round(v).toLocaleString('en-US'):v>=1000000 ? v/1000000+'M' : v>=1000 ? v/1000+'k' : v;
        body += `<text x="${x(v)}" y="${bottom+23}" text-anchor="${x(v)>right-28?'end':'middle'}">${label}</text>`;
      }
      const trace = samples.map(({step,avg},i)=>(i?'L':'M') + x(step).toFixed(2) + ',' + y(avg).toFixed(2)).join('');
      svg.setAttribute('viewBox','0 0 '+width+' '+height);
      svg.innerHTML = body + `
        <text x="${right}" y="${height-5}" text-anchor="end">Learner updates</text>
        ${win.defs}<g ${win.clip}><path d="${trace}" stroke="#637b12" stroke-width="1.7" fill="none" stroke-linejoin="round"/>
        ${boundaries.map(v=>'<path d="M'+x(v)+' '+top+'V'+bottom+'" stroke="#b65c24" stroke-width="1.6"/>').join('')}
        <line y1="${top}" y2="${bottom}" stroke="#17191c" stroke-opacity=".5"/>
        <rect class="loss-point" width="10" height="10" transform="translate(-5 -5)" fill="#637b12" stroke="white" stroke-width="2"/></g>`;
      marker = svg.querySelector('.loss-point');
      cursor = svg.querySelector('line');
      get('.dg-legend').innerHTML = '<code>'+metric.value+'</code> on a '+
        (signed?'symmetric log scale, threshold 0.01':'log scale')+
        (boundaries.length?' <strong>Unverified restart at update '+boundaries[0].toLocaleString('en-US')+'</strong>':'');
      inspect(index);
    }
    function pointer(event) {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const px = (event.clientX-rect.left)*width/rect.width;
      let lo=0, hi=samples.length-1;
      while (lo<hi) {
        const mid=Math.floor((lo+hi)/2);
        if (x(samples[mid].step)<px) lo=mid+1;
        else hi=mid;
      }
      inspect(lo>0 && px < (x(samples[lo-1].step)+x(samples[lo].step))/2 ? lo-1 : lo);
    }
    plot.addEventListener('pointerdown',e=>{plot.setPointerCapture(e.pointerId);pointer(e)});
    plot.addEventListener('pointermove',pointer);
    plot.addEventListener('keydown',e=>{
      const target = {ArrowLeft:index-1, ArrowRight:index+1, ArrowUp:index+1, ArrowDown:index-1, Home:0, End:samples.length-1, PageUp:index+20, PageDown:index-20}[e.key];
      if(target === undefined)return;
      e.preventDefault();
      inspect(target);
    });
    agent.value=viewState.read('loss',names);
    viewState.restoreRange('smooth',smoothing);
    const saveLoss=()=>viewState.save('diagnostics',{loss:agent.value,metric:metric.value,smooth:smoothing.value});
    agent.addEventListener('change',()=>{chooseAgent();saveLoss()});
    metric.addEventListener('change',()=>{chooseMetric();saveLoss()});
    smoothing.addEventListener('change',saveLoss);
    smoothing.addEventListener('input',smooth);
    chooseAgent(true);
    new ResizeObserver(()=>{ if (plot.clientWidth !== width) draw() }).observe(plot);
  }
})();
