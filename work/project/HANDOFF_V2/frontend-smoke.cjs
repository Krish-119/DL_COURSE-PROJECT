const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { chromium } = require("playwright");
const server = spawn("cmd.exe", ["/d","/c","v2\\launch-demo.cmd","--port","8795"], {windowsHide:true,stdio:"ignore"});
const root = "http://127.0.0.1:8795";
function wav() {
  const count = 32000;
  const b = Buffer.alloc(44 + 2 * count);
  b.write("RIFF"); b.writeUInt32LE(b.length - 8,4); b.write("WAVEfmt ",8);
  b.writeUInt32LE(16,16); b.writeUInt16LE(1,20); b.writeUInt16LE(1,22);
  b.writeUInt32LE(16000,24); b.writeUInt32LE(32000,28); b.writeUInt16LE(2,32);
  b.writeUInt16LE(16,34); b.write("data",36); b.writeUInt32LE(count * 2,40);
  for(let i=0;i<count;i++) b.writeInt16LE(Math.round(5500*Math.sin(i*.087)),44+2*i);
  return b;
}
(async () => {
let browser;
try {
  for(let i=0;;i++) {
    try {if ((await fetch(root)).ok) break;} catch {}
    if(i===45) throw Error("Server did not start");
    await new Promise(resolve=>setTimeout(resolve,1000));
  }
  browser = await chromium.launch({executablePath:"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"});
  const page = await browser.newPage({viewport:{width:1366,height:900}});
  const errors = [];
  const network = [];
  page.on("pageerror", e=>errors.push(e.message));
  await page.route("**/*", route => {
    if (route.request().url().startsWith(root)) return route.continue();
    network.push(route.request().url()); return route.abort();
  });
  await page.goto(root);
  await page.getByText("9.80%",{exact:true}).waitFor();
  await page.getByText("43.50%",{exact:true}).waitFor();
  await page.getByRole("link",{name:"Dataset Benchmarks"}).click();
  await page.locator("#dataset").selectOption("in-the-wild");
  await page.getByRole("cell",{name:"43.50%",exact:true}).waitFor();
  await page.getByRole("link",{name:"Research Analytics"}).click();
  await page.getByAltText("ROC curve").scrollIntoViewIfNeeded();
  await page.waitForFunction(()=>document.querySelector('img[alt="ROC curve"]').naturalWidth>0);
  await page.locator("#model").selectOption("M1");
  await page.getByRole("link",{name:"Model Architecture"}).click();
  await page.getByRole("button",{name:"Fusion"}).click();
  await page.getByText(/B0 takes the elementwise maximum/).waitFor();
  await page.getByRole("link",{name:"Audio Analysis"}).click();
  await page.locator("#file").setInputFiles({name:"unsupported.txt",mimeType:"text/plain",buffer:Buffer.from("test")});
  await page.getByText(/Choose a nonempty WAV/).waitFor();
  await page.locator("#file").setInputFiles({name:"invalid.wav",mimeType:"audio/wav",buffer:Buffer.from("test")});
  await page.getByRole("button",{name:"Analyze audio",exact:true}).click();
  await page.waitForSelector("#status.error");
  await page.locator("#file").setInputFiles({name:"test.wav",mimeType:"audio/wav",buffer:wav()});
  await page.waitForFunction(()=>document.querySelector("audio").duration===2);
  await page.locator("audio").evaluate(element=>element.play());
  await page.waitForFunction(()=>document.querySelector("audio").currentTime>0);
  const analyzed = page.waitForResponse(response=>response.url().includes("/api/analyze"));
  await page.getByRole("button",{name:"Analyze audio",exact:true}).click();
  const result = await (await analyzed).json();
  await page.getByText("Analysis complete.",{exact:true}).waitFor();
  await page.locator("#waveform").waitFor();
  await page.locator("#spectrogram").waitFor();
  assert.equal(result.predictions.length,3);
  assert(result.predictions.slice(0,2).every(item=>item.label && item.inference_ms>0));
  assert.equal(result.predictions[2].status,"pending");
  await page.getByRole("link",{name:"Model Comparison"}).click();
  await page.getByText("Evaluation pending",{exact:true}).waitFor();
  await page.getByRole("link",{name:"Demo Mode"}).click();
  await page.getByText("Technical details",{exact:true}).click();
  await page.locator("#waveform").waitFor();
  await page.setViewportSize({width:390,height:800});
  assert(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
  assert.deepEqual(errors,[]);
  assert.deepEqual(network,[]);
  console.log(JSON.stringify({browser:"Chrome",viewport:[1366,390],predictions:result.predictions.map(p=>[p.model,p.label,p.inference_ms]),analysis_ms:result.analysis_ms,regions:result.regions,offline:true}));
} finally {
  if(browser) await browser.close();
  spawn("taskkill.exe",["/pid",String(server.pid),"/t","/f"],{windowsHide:true,stdio:"ignore"});
}
})().catch(error=>{console.error(error);process.exitCode=1;});

