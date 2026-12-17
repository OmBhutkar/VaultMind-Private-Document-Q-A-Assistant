/*
 * Renders tests/data/ocr_samples/manifest.json into one PNG per sample, with Chrome,
 * so Indic and Arabic text is shaped correctly (Pillow without libraqm gets conjuncts
 * and vowel signs wrong, and a wrongly drawn test image proves nothing about OCR).
 *
 * The PNGs are committed; this only needs running to change the samples:
 *     npm install puppeteer-core
 *     CHROME="C:/Program Files/Google/Chrome/Application/chrome.exe" node generate_samples.js
 */
const fs = require('fs');
const path = require('path');
const puppeteer = require('puppeteer-core');

const CHROME = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const manifest = JSON.parse(fs.readFileSync(path.join(__dirname, 'manifest.json'), 'utf8'));
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const RTL = /[\u0590-\u08FF]/;

function page(sample) {
  const rtlLines = new Set(sample.rtl_lines || []);
  let body;
  if (sample.table) {
    const rows = sample.table.map((r, i) => `<tr>${r.map((c) => `<${i ? 'td' : 'th'}>${esc(c)}</${i ? 'td' : 'th'}>`).join('')}</tr>`);
    body = `<table>${rows.join('')}</table>`;
  } else {
    body = sample.lines.map((line, i) => {
      const rtl = sample.rtl ? true : rtlLines.has(i);
      return `<p dir="${rtl ? 'rtl' : 'ltr'}" style="text-align:${rtl ? 'right' : 'left'}">${esc(line)}</p>`;
    }).join('');
  }
  return `<!doctype html><meta charset="utf-8"><style>
    body { margin: 0; padding: 36px 44px; background: #fff; color: #000; width: 960px;
           font: 34px/1.7 "Nirmala UI", "Segoe UI", "Malgun Gothic", "Microsoft YaHei", "Yu Gothic", "Leelawadee UI", Arial, sans-serif; }
    p { margin: 0 0 10px; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 2px solid #000; padding: 8px 18px; text-align: left; }
  </style><body>${body}</body>`;
}

(async () => {
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ['--no-sandbox'] });
  const tab = await browser.newPage();
  await tab.setViewport({ width: 1050, height: 400, deviceScaleFactor: 1 });
  for (const sample of manifest.samples) {
    await tab.setContent(page(sample), { waitUntil: 'load' });
    await tab.evaluate(() => document.fonts.ready);
    const height = await tab.evaluate(() => document.body.scrollHeight);
    await tab.screenshot({ path: path.join(__dirname, `${sample.id}.png`), clip: { x: 0, y: 0, width: 1050, height: height + 8 } });
    console.log('rendered', sample.id);
  }
  await browser.close();
})();
