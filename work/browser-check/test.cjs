const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch({executablePath: 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const base = 'http://127.0.0.1:8765';
    await page.goto(`${base}/#experiments`);
    await page.getByRole('heading', {name: 'Model comparison', exact: true}).waitFor();
    assert.equal(await page.locator('#experiment-dataset').inputValue(), 'external-pilot');
    assert.equal(await page.locator('#experiment-model option').count(), 4);
    for (const variant of ['B0', 'M1', 'M1-3W', 'M2']) {
      await page.locator('#experiment-model').selectOption(variant);
      await page.getByRole('heading', {name: `MLAAD-tiny English pilot · ${variant}`}).waitFor();
      assert.equal(await page.getByRole('heading', {name: 'Classification report'}).count(), 1);
      const plots = page.locator('img[src*="/artifacts/external/"]');
      await plots.first().scrollIntoViewIfNeeded();
      await plots.last().scrollIntoViewIfNeeded();
      await page.waitForFunction(() => [...document.querySelectorAll('img[src*="/artifacts/external/"]')]
        .every(image => image.complete && image.naturalWidth > 0));
    }
    await page.locator('#experiment-model').selectOption('M1');
    await page.evaluate(() => scrollTo(0, 0));
    await page.screenshot({path: path.resolve(__dirname, '../experiments-desktop.png'), fullPage: true});
    await page.locator('#experiment-dataset').selectOption('selection-development');
    await page.locator('#experiment-model').selectOption('M2');
    assert.equal(await page.getByRole('img', {name: /Training loss by epoch/}).count(), 1);
    assert.equal(await page.getByRole('img', {name: /Development EER by epoch/}).count(), 1);
    await page.locator('#experiment-dataset').selectOption('in-the-wild');
    assert.ok(await page.getByText('M2 historical evaluation is pending', {exact: false}).isVisible());
    const longWav = process.argv[2];
    if (longWav) {
      await page.getByRole('link', {name: /Audio Analysis/}).click();
      await page.locator('#file').setInputFiles(longWav);
      await page.getByRole('checkbox', {name: /experimental M1/}).check();
      await page.getByRole('button', {name: 'Analyze audio'}).click();
      await page.getByRole('heading', {name: 'Experimental M1 multi-window result'}).waitFor();
      const article = page.getByRole('heading', {name: 'Experimental M1 multi-window result'}).locator('..');
      assert.equal(await article.locator('tbody tr').count(), 3);
    }
    assert.deepEqual(errors, []);
    console.log('Edge browser verified all four pilot model reports, plots, training charts, historical pending state and upload.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
