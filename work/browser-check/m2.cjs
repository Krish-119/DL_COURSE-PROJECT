const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const path = require("node:path");
(async()=>{
 const browser = await chromium.launch({executablePath:"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",headless:true});
 try {
 const page=await browser.newPage({viewport:{width:1440,height:1000}});
 page.setDefaultTimeout(9000); page.on("pageerror",console.log); page.on("requestfailed",r=>console.log(r.url()));
 const errors=[];
 page.on("pageerror",e=>errors.push(e.message));
 const base="http://127.0.0.1:8765/";
 await page.goto(base+"#experiments");
 await page.locator("#experiment-model").waitFor();
 assert.equal(await page.locator("#experiment-model").inputValue(),"M2");
 assert.equal(await page.locator("#experiment-dataset").inputValue(),"asv5-four");
 console.log(await page.locator("table").first().innerText());
 for(const [key,n] of [["asv5-four",6],["external-pilot",4],["codec-asv5",2]]){
 await page.locator("#experiment-dataset").selectOption(key);
 let options=await page.locator("#experiment-model option").allTextContents();
 assert.equal(options.length,n);
 for(const model of options){
 await page.locator("#experiment-model").selectOption(model);
 assert.equal(await page.locator(".matrix-value").count(),4);
 const imgs=page.locator('img[src*="/artifacts/external/"]');
 assert.ok(await imgs.count()>=3);
 await imgs.evaluateAll(images=>Promise.all(images.map(i=>{i.loading="eager";return i.decode()})));
 assert.ok((await page.locator("body").innerText()).includes("Macro average"));
 if(key==="asv5-four"&&model==="M2"){
 await page.evaluate(()=>scrollTo(0,0));
 await page.screenshot({path:path.resolve(__dirname,"../../outputs/Experiments.png"),fullPage:true});
 }
 }
 console.log(key,"charts OK");
 }
 for(const name of [/Training loss by epoch/,/Development EER by epoch/])assert.equal(await page.getByRole("img",{name}).count(),1);
 await page.goto(base+"#analysis");
 for(const file of ["human voice.wav","AI-Voice-Ravi.wav"]){
 await page.locator("#file").setInputFiles(path.resolve(__dirname,"../../outputs",file));

 await page.locator("#analyze").click();
 await page.getByText(/Zero or higher suggests AI/).waitFor();
 console.log(file,await page.locator("body").innerText().then(t=>t.split("Model decisions").pop()));
  }
 await page.goto(base+"#comparison");
 await page.getByText(/Zero or higher suggests AI/).waitFor();
 assert.equal(await page.locator("tbody tr").count(),6);
 assert.deepEqual(errors,[]);
 console.log("Comparison and uploads OK");
 } finally {await browser.close()}
})().catch(e=>{console.error(e); process.exitCode=1})


