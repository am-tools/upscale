// Password lock for the site's pages. The pages are stored encrypted (AES-256-GCM).
//   SITE_PASS=.... node lock.mjs open   -> plain HTML again, to edit it
//   SITE_PASS=.... node lock.mjs lock   -> encrypt before committing (a new SITE_PASS here changes the password)
// Never commit the opened pages. SALT is shared with /spin360/ so one login opens everything.
import { readFileSync as r, writeFileSync as w } from 'fs';
import { webcrypto as c } from 'crypto';
const PAGES = ['index.html', 'upscale.html', 'pdf.html', 'compress.html', 'stage/index.html', 'stage/pdf.html'];
const SALT = 'eLsAq88Z3EkCvNfVU1imYA==', N = 2000000;
const pass = process.env.SITE_PASS, mode = process.argv[2];
if (!/^\d{4}$/.test(pass || '') || !['open', 'lock'].includes(mode)) throw new Error('SITE_PASS=4 digits node lock.mjs open|lock');
const b = x => Buffer.from(x).toString('base64');
const base = await c.subtle.importKey('raw', Buffer.from(pass), 'PBKDF2', false, ['deriveBits']);
const bits = await c.subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: Buffer.from(SALT, 'base64'), iterations: N }, base, 256);
const key = await c.subtle.importKey('raw', bits, 'AES-GCM', false, ['encrypt', 'decrypt']);
const gate = r('lock.template.html', 'utf8');
for (const f of PAGES) {
  const s = r(f, 'utf8'), m = s.match(/const LOCKED = (\{.*?\});/);
  if (mode === 'open') {
    if (!m) continue;
    const d = JSON.parse(m[1]);
    w(f, Buffer.from(await c.subtle.decrypt({ name: 'AES-GCM', iv: Buffer.from(d.iv, 'base64') }, key, Buffer.from(d.box, 'base64'))));
  } else {
    if (m) throw new Error(f + ' is already locked: run open first');
    const iv = c.getRandomValues(new Uint8Array(12));
    const box = b(await c.subtle.encrypt({ name: 'AES-GCM', iv }, key, Buffer.from(s)));
    w(f, gate.replace('{/*data*/}', () => JSON.stringify({ n: N, salt: SALT, iv: b(iv), box })));
  }
  console.log(mode, f);
}
