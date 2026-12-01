// A configured live demo must wait for motion, report failures, then accept live controls.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({args:['--no-sandbox','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
 try {
  const page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.addInitScript(()=>{
   window.__BraceConnectionCommands=[];
   const NativeSocket=window.WebSocket;
   window.WebSocket=class extends NativeSocket {
    send(data){try{const message=JSON.parse(data);if(['command','style'].includes(message.type))window.__BraceConnectionCommands.push(message)}catch{}return super.send(data)}
   };
  });
  let blocked=true;
  await page.routeWebSocket(/.*/,ws=>{
   if(blocked) return; // Open socket with no hello or frames: exercise the response timeout.
   ws.connectToServer();
  });
  const target=process.env.BRACE_TEST_URL||'http://127.0.0.1:8080/';
  await page.goto(target);
  await page.waitForFunction(()=>window.BraceConnection?.state==='unavailable'&&document.querySelector('.brace-gym [role=status]'),null,{timeout:120000});
  assert.equal(await page.evaluate(()=>window.BraceGym.ready),false);
  assert.match(await page.locator('.brace-gym [role=status]').textContent(),/unavailable|timed out/i);
  const time=await page.evaluate(()=>window.BraceGym.force?.().time??0);
  await page.waitForTimeout(1000);
  assert.equal(await page.evaluate(()=>window.BraceGym.force?.().time??0),time,'offline live session must not run the recorded trajectory');
  console.log('PASS missing generator reports failure and keeps simulation paused');
  blocked=false;
  await page.waitForFunction(()=>window.BraceGym?.ready,null,{timeout:90000});
  assert.equal(await page.evaluate(()=>window.BraceConnection.state),'ready');
  await page.getByRole('button',{name:'Slow walk',exact:false}).click();
  const before=await page.evaluate(()=>window.BraceGym.force());
  await page.keyboard.down('w');
  await page.waitForFunction(()=>window.__BraceConnectionCommands.some(m=>m.type==='command'&&m.forward>0));
  // The policy reads future poses: let the already-buffered idle frames pass before expecting
  // the new walking command to move the robot.
  await page.waitForFunction(start=>{
   const now=window.BraceGym.force();
   return now.time>start.time+1&&Math.hypot(now.root[0]-start.root[0],now.root[1]-start.root[1])>.1;
  },before,{timeout:45000});
  await page.keyboard.up('w');
  const after=await page.evaluate(()=>window.BraceGym.force());
  assert(Math.hypot(after.root[0]-before.root[0],after.root[1]-before.root[1])>.05,'live walking must move the simulated robot');
  assert(await page.evaluate(()=>window.__BraceConnectionCommands.some(m=>m.type==='style'&&m.name==='slow_walk')));
  await page.getByRole('button',{name:'Equip dumbbells 1 kg each',exact:true}).click();
  await page.waitForFunction(()=>window.BraceGym.physics().applied==='dumbbells',null,{timeout:30000});
  assert.deepEqual(await page.evaluate(()=>window.BraceGym.physics().masses),[1,1]);
  assert.deepEqual(errors,[]);
  console.log('PASS reconnect resumes live motion, keyboard steering, style selection and physical equipment');
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
