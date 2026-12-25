(() => {
  'use strict';
  const root = document.getElementById('system');
  if (!root) return;

  // Pin implementation links to the revision used by the Python tutorial (1.5.2).
  const repo = 'https://github.com/TrackmaniaRL/TrackmaniaRL/blob/v1.5.2/';
  const stages = [
    {
      label: 'Trackmania',
      title: 'Check the track',
      body: 'When I open TMRL-TEST, the library checks the map ID against the one I saved with the road boundaries.',
      source: 'trackmania/environment/openplanet.py',
      icon: '<rect x="3" y="6" width="42" height="30" rx="4"/><path d="M17 42h14M24 36v6M9 31c4-8 9-9 12-10s6-3 5-7m10 17c0-6-3-7-5-10s-2-5-1-7"/>'
    },
    {
      label: 'Openplanet',
      title: 'Read the telemetry',
      body: 'The TrackmaniaRL Connect plugin sends 33 values per frame, from the car’s position and velocity to the slip at each wheel.',
      source: 'openplanet/TrackmaniaRLConnect/Telemetry.as',
      icon: '<path d="M3 25h8l5-12 8 26 6-31 6 22 3-5h6"/>'
    },
    {
      label: 'Environment',
      title: 'Score each move',
      body: 'After each move, the environment reads the next frame and calculates a reward. It combines the car’s new state with the road geometry to form the next observation.',
      source: 'trackmania/environment/step.py',
      icon: '<path d="m3 32 21 11 21-11M3 24l21 11 21-11M3 16 24 5l21 11-21 11zM12 21l12-1 1-7 11-2"/>'
    },
    {
      label: 'Actor',
      title: 'Choose a move',
      body: 'In this example, QR-DQN scores 78 moves every 50 ms. The actor sends the highest-scoring move to the game and records what happens next.',
      source: 'distributed/actor/collection.py',
      icon: '<circle cx="24" cy="24" r="19"/><circle cx="24" cy="24" r="4"/><path d="M5 22h15m8 0h15M24 28v15M24 5v5M6 30c6 0 12 4 12 12M42 30c-6 0-12 4-12 12"/>'
    },
    {
      label: 'Replay buffer',
      title: 'Save the experience',
      body: 'I store each action and its reward with the observations before and after it. In this setup the buffer holds a million of these transitions, so the learner can revisit an earlier corner.',
      source: 'core/replay/store.py',
      icon: '<ellipse cx="24" cy="11" rx="17" ry="6"/><path d="M7 11v26a17 6 0 0 0 34 0V11M7 24a17 6 0 0 0 34 0"/>'
    },
    {
      label: 'Learner',
      title: 'Train the model',
      body: 'While the actor drives, the learner samples 256 transitions at a time, updates the network on the GPU and sends the new weights to the actor.',
      source: 'distributed/coordinator/learning.py',
      icon: '<path d="M11 12l9 8M11 36l9-8m8-8 9-8m-9 16 9 8M11 36l26-24M11 12l26 24"/><circle cx="24" cy="24" r="6" fill="#191b1e"/><circle cx="8" cy="9" r="4"/><circle cx="8" cy="39" r="4"/><circle cx="40" cy="9" r="4"/><circle cx="40" cy="39" r="4"/>'
    },
    {
      label: 'Checkpoint',
      title: 'Save an agent',
      body: 'To test an agent later, I only need its policy. To resume training, I also save the learner state, replay buffer, sampler and counters.',
      source: 'distributed/coordinator/checkpoint.py',
      icon: '<path d="M8 5h24l9 9v26a3 3 0 0 1-3 3H10a3 3 0 0 1-3-3V8a3 3 0 0 1 3-3M15 5v12h17V5M15 43V26h18v17M26 10v3"/>'
    },
    {
      label: 'Evaluation',
      title: 'Test the agent',
      body: 'I load the saved policy into Trackmania and log every attempt. A run that ends in a crash still counts towards the finish rate.',
      source: 'trackmania/evaluation/evaluator.py',
      icon: '<path d="M8 43V5h32v24H8"/><path fill="currentColor" stroke="none" d="M8 5h8v8H8zM24 5h8v8h-8zM16 13h8v8h-8zM32 13h8v8h-8zM8 21h8v8H8zM24 21h8v8h-8z"/>'
    }
  ];
  // One arrow per stage and two feedback paths. The tall layout follows the same order down, then up.
  const routes = {
    wide: {
      box: '0 0 800 340',
      edges: [
        [0,'M150 90H250'], [1,'M350 90H450'], [2,'M550 90H650'], [3,'M719 151V208'],
        [4,'M650 246H550'], [5,'M450 246H350'], [6,'M250 246H150'],
        [3,'M700 50V42Q700 18 673 18H127Q100 18 100 42V50'],
        [5,'M500 208V201Q500 180 523 180H660Q681 180 681 157V151']
      ]
    },
    tall: {
      box: '0 0 360 420',
      edges: [
        [0,'M90 87V115'], [1,'M90 190V218'], [2,'M90 293V321'], [3,'M133 351H227'],
        [4,'M270 321V293'], [5,'M270 218V190'], [6,'M270 115V87'],
        [3,'M48 351H32Q10 351 10 328V65Q10 42 32 42H48'],
        [5,'M228 248H200Q175 248 175 273V291Q175 310 153 310H133Q114 310 114 326']
      ]
    }
  };
  const flow = (mode) => {
    const {box,edges}=routes[mode];
    return `<svg class="sys-paths sys-${mode}" viewBox="${box}" preserveAspectRatio="none" aria-hidden="true">
      <defs><marker id="sys-tip-${mode}" markerWidth="8" markerHeight="10" refX="6" refY="5" orient="auto" markerUnits="userSpaceOnUse"><path d="M1 1 6 5 1 9" stroke="#a0a4ab" stroke-width="1.6" fill="none"/></marker></defs>
      ${edges.map(([n,d])=>`<path data-out="${n}" d="${d}" marker-end="url(#sys-tip-${mode})"/>`).join('')}
    </svg>`;
  };
  const chevron = '<svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6"><path d="m7 4 6 6-6 6"/></svg>';
  const outside = '<svg aria-hidden="true" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><path d="m3 13 10-10M3 3h10v10"/></svg>';

  root.innerHTML=`<div class="wide sys-architecture">
    <div class="sys-board">
      <div class="sys-label"><h3>How in-game training works</h3><span>QR-DQN example</span></div>
      <div class="sys-graph" role="group" aria-label="QR-DQN distributed training stages">
        ${flow('wide')}${flow('tall')}
        <span class="sys-controls">Controls</span><span class="sys-weights">Weights</span>
        ${stages.map((s,i)=>`<button type="button" class="sys-node" data-stage="${i}" aria-pressed="false" aria-controls="sys-detail">
          <svg viewBox="0 0 48 48" stroke="currentColor" stroke-width="2.15" stroke-linecap="round" stroke-linejoin="round" fill="none" aria-hidden="true">${s.icon}</svg>
          <span>${s.label}</span></button>`).join('')}
      </div>
    </div>
    <div class="sys-reader">
      <div class="sys-browse">
        <span class="sys-page"></span>
        <button type="button" aria-label="Previous stage">${chevron}</button>
        <button type="button" aria-label="Next stage">${chevron}</button>
      </div>
      <div id="sys-detail" aria-live="polite" aria-atomic="true"></div>
    </div>
  </div>`;

  const nodes=[...root.querySelectorAll('.sys-node')];
  const arrows=root.querySelectorAll('.sys-paths [data-out]');
  const detail=root.querySelector('#sys-detail');
  const motion=window.matchMedia('(prefers-reduced-motion: reduce)');
  function reveal(el) {
    if (!motion.matches && el.animate) el.animate([{opacity:.3,transform:'translateY(5px)'},{opacity:1,transform:'none'}],{duration:270,easing:'ease-out'});
  }
  let stage;
  function showStage(index) {
    if (stage===index) return;
    if (stage!==undefined) viewState.save('system',{stage:index+1});
    stage=index;
    nodes.forEach((node,i)=>node.setAttribute('aria-pressed',String(i===index)));
    arrows.forEach(path=>path.classList.toggle('sys-active',Number(path.dataset.out)===index));
    const s=stages[index];
    root.querySelector('.sys-page').textContent=`${index+1} of ${stages.length}`;
    detail.innerHTML=`<h4>${s.title}</h4><p>${s.body}</p><a href="${repo+(s.source.startsWith('openplanet/')?'':'trackmaniarl/')+s.source}" aria-label="Read the ${s.label} source on GitHub">View source ${outside}</a>`;
    reveal(detail);
  }
  nodes.forEach((b,i)=>b.onclick=()=>showStage(i));
  root.querySelectorAll('.sys-browse button').forEach((b,i)=>{
    b.onclick=()=>showStage((stage+stages.length+(i?1:-1))%stages.length);
  });
  showStage(viewState.read('stage',stages.map((s,i)=>i+1))-1);

  // Selected fields from experiments/tmrl_test_comparison/configs/full/*-s17.yaml.
  // The head and strategy are siblings in model_factory.kwargs. Actor-critic
  // templates select a learner and pass the algorithm to a shared factory.
  const algorithms = [
    {
      name:'IQN', file:'iqn', title:'Sampled quantiles',
      head:'trackmania.models.graph.encoders:DuelingImplicitQuantileHead', strategy:'RandomQuantileStrategy',
      note:'IQN estimates a range of possible returns for each action. I sampled 64 quantile levels at random during training and used 32 evenly spaced levels for evaluation.',
      source:'models/strategies/random_quantiles.py'
    },
    {
      name:'QR-DQN', file:'qr', title:'Fixed quantiles',
      head:'models.heads:FixedQuantileHead', strategy:'FixedQuantileStrategy',
      note:'QR-DQN predicts returns at 64 fixed quantile levels for each action. In a race, it picks the action with the highest average prediction.',
      source:'models/strategies/fixed_quantiles.py'
    },
    {
      name:'FQF*', file:'fqf', title:'Learned quantile intervals',
      head:'trackmania.models.graph.encoders:DuelingImplicitQuantileHead', strategy:'LearnedFractionStrategy',
      note:'FQF learns the widths of 64 quantile intervals. My FQF* run weighted targets by interval width. The standard strategy shown here gives each target equal weight.',
      source:'models/strategies/learned_fractions.py'
    },
    {
      name:'Q', file:'q', title:'One score per action',
      head:'models.heads:ScalarQHead', strategy:'ScalarValueStrategy',
      note:'I trained this network to predict how much future reward each move would earn on average. In a race, the agent picks the move with the highest score.',
      source:'models/strategies/scalar.py'
    },
    {
      name:'DSAC', file:'discrete-sac', title:'A probability for each action',
      learner:'StableDiscreteSoftActorCritic',
      note:'Stable Discrete SAC learns a probability for each of the 78 actions. Two critics estimate what each move is worth and guide the policy as it learns.',
      source:'algorithms/discrete_sac/learner.py'
    },
    {
      name:'PPO', file:'ppo', title:'Learn from recent drives',
      learner:'ProximalPolicyOptimization',
      note:'I let PPO drive for 2,048 steps, then trained it on that batch for ten passes. The updated policy collected the next batch.',
      source:'algorithms/ppo/learner.py'
    },
    {
      name:'SAC', file:'sac', title:'Two critics',
      learner:'SoftActorCritic',
      note:'Two critics estimate the return from a given steering and pedal command. An entropy bonus encourages the agent to try different inputs during training.',
      source:'algorithms/sac/learner.py'
    },
    {
      name:'TQC', file:'tqc', title:'Trim optimistic predictions',
      learner:'TruncatedQuantileCritic',
      note:'Each critic predicts a distribution of returns. TQC pools the predictions and drops the highest estimates when it calculates the training target.',
      source:'algorithms/sac/tqc.py'
    },
    {
      name:'REDQ', file:'redq', title:'An ensemble of critics',
      learner:'RandomizedEnsembleSAC',
      note:'For each update, REDQ picks two of ten target critics at random and uses the lower estimate. I updated the policy once every 20 critic updates.',
      source:'algorithms/sac/redq.py'
    }
  ];
  const picker = (group,items)=>`<div role="group" aria-label="${group} control">
    <span>${group} control</span>
    <div>${items.map(a=>`<button type="button" aria-controls="sys-example" aria-pressed="false">${a.name}</button>`).join('')}</div>
  </div>`;
  root.insertAdjacentHTML('beforeend',`
    <div class="text sys-intro">
      <h3>How the agents choose a move</h3>
      <p>I kept the map, telemetry and road encoder fixed. Five agents chose from 78 moves, while the other four set steering and pedal levels directly.</p>
    </div>
    <div class="wide sys-compare" id="algorithms">
      <div class="sys-pickers">
        ${picker('Discrete',algorithms.slice(0,5))}${picker('Continuous',algorithms.slice(5))}
      </div>
      <div id="sys-example" aria-live="polite" aria-atomic="true"></div>
      <p class="sys-caption"><a href="#settings" id="sys-settings">Compare training settings</a></p>
    </div>`);
  root.querySelector('#sys-settings').onclick=()=>{
    const settings=document.getElementById('settings');
    if(settings) settings.open=true;
  };

  function outputShape(discrete) {
    const grid=Array.from({length:78},(_,i)=>`<rect x="${(i%13)*5}" y="${Math.floor(i/13)*5}" width="4" height="4" rx=".7"/>`).join('');
    const axes=[4,14,24].map(y=>`<path stroke="currentColor" stroke-width="2" d="M1 ${y}H63m-62 -3v6m62 -6v6"/>`).join('');
    return `<svg aria-hidden="true" viewBox="0 0 64 29" fill="currentColor">${discrete?grid:axes}</svg><span>${discrete?'13 steering positions × 6 pedal combinations':'3 continuous values for gas, brake and steering'}</span>`;
  }
  // Keep the module path and exact class name visible even on narrow screens.
  function pathLine(path) {
    const [module,name]=path.split(':');
    const pathParts = module.replaceAll('.', '.<wbr>');
    return `<span class="sys-path-line">  class_path: <wbr>trackmaniarl.<wbr>${pathParts}:<wbr><mark>${name}</mark></span>`;
  }
  function excerpt(a) {
    if(a.head){
      return `head:
${pathLine(a.head)}
strategy:
${pathLine('models.strategies:'+a.strategy)}`;
    }
    return `learner:
${pathLine('algorithms:'+a.learner)}
model_factory:
${pathLine('models.sensor_actor_critic:SensorActorCriticModelFactory')}
  kwargs:
    algorithm: <mark>${a.file}</mark>`;
  }
  const example=root.querySelector('#sys-example');
  const choices=[...root.querySelectorAll('.sys-pickers button')];
  function select(index) {
    const a=algorithms[index];
    choices.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
    example.innerHTML=`<div class="sys-explanation">
      <h4>${a.title}</h4>
      <p>${a.note}</p>
      <div class="sys-output">${outputShape(index<5)}</div>
    </div>
    <div class="sys-sample">
      <div><span>${a.file}-s17.yaml</span><a href="${repo+'trackmaniarl/'+a.source}" aria-label="Read the ${a.name} implementation on GitHub">Implementation ${outside}</a></div>
      <pre><code>${excerpt(a)}</code></pre>
    </div>`;
    reveal(example);
  }
  choices.forEach((b,i)=>b.onclick=()=>{select(i);viewState.save("algorithms",{algorithm:algorithms[i].name})});
  const names=algorithms.map(a=>a.name);
  select(names.indexOf(viewState.read('algorithm',names)));
})();
