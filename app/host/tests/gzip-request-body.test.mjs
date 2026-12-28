// Request-body Content-Encoding: gzip decoding (responses stay uncompressed).
import test from 'node:test';
import assert from 'node:assert/strict';
import { Readable } from 'node:stream';
import { gzipSync } from 'node:zlib';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import net from 'node:net';
import { fileURLToPath } from 'node:url';
import { InvalidJsonError, RequestBodyError, readBody } from '../server/util.mjs';
import { createRequestGuard } from '../server/request-guard.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const delay = ms => new Promise(r => setTimeout(r, ms));

function fakeReq(buf, headers = {}) {
  const stream = Readable.from(buf.length ? [buf] : []);
  stream.headers = headers;
  return stream;
}

async function freePort() {
  const s = net.createServer();
  await new Promise(r => s.listen(0, '127.0.0.1', r));
  const p = s.address().port;
  await new Promise(r => s.close(r));
  return p;
}

async function startHost() {
  const home = await mkdtemp(join(tmpdir(), 'strata-host-gzip-'));
  await mkdir(join(home, 'dist'));
  await writeFile(join(home, 'dist', 'index.html'), '<!doctype html><html><head><title>Strata</title></head><body></body></html>');
  const port = await freePort();
  const env = {
    ...process.env,
    STRATA_HOME: home,
    STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_PORT: String(port),
    STRATA_DIST: join(home, 'dist'),
    STRATA_AGENT: 'off',
    STRATA_SHARE_PORT: String(await freePort()),
    STRATA_TUNNEL_PORT: String(await freePort()),
    STRATA_REAL_ENGINE: '1',
    STRATA_SETTINGS_FILE: join(home, 'app-settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'),
    LOCALAPPDATA: join(home, 'Local'),
    APPDATA: join(home, 'Roaming'),
    XDG_DATA_HOME: join(home, 'xdg-data'),
    XDG_STATE_HOME: join(home, 'xdg-state'),
    XDG_CONFIG_HOME: join(home, 'xdg-config'),
    HOME: home,
    USERPROFILE: home,
  };
  delete env.STRATA_PACKAGED;
  const host = spawn(process.execPath, ['server/index.mjs'], { cwd: root, stdio: 'ignore', env });
  const exit = new Promise(r => host.once('exit', (code, signal) => r({ code, signal })));
  let up = false;
  for (let i = 0; i < 150 && !up; i++) {
    try { up = (await fetch(`http://127.0.0.1:${port}/api/health`)).ok; } catch { await delay(100); }
  }
  assert.ok(up, 'host started');
  return {
    port,
    done: async () => {
      host.kill('SIGKILL');
      await exit;
      await rm(home, { recursive: true, force: true }).catch(() => {});
    },
  };
}

function rawPost(port, path, headers, bodyBuf) {
  return new Promise((resolve, reject) => {
    const socket = net.connect(port, '127.0.0.1');
    const chunks = [];
    const all = {
      Host: `127.0.0.1:${port}`,
      'Content-Type': 'application/json',
      'Content-Length': String(bodyBuf.length),
      Connection: 'close',
      ...headers,
    };
    const head = `POST ${path} HTTP/1.1\r\n${Object.entries(all).map(([k, v]) => `${k}: ${v}`).join('\r\n')}\r\n\r\n`;
    socket.on('connect', () => {
      socket.write(head);
      if (bodyBuf.length) socket.write(bodyBuf);
    });
    socket.on('data', c => chunks.push(c));
    socket.on('error', reject);
    socket.on('end', () => {
      const data = Buffer.concat(chunks).toString('utf8');
      const [rawHead, ...rest] = data.split('\r\n\r\n');
      const lines = rawHead.split('\r\n');
      const status = Number(/^HTTP\/1\.[01] (\d{3})/.exec(lines[0])?.[1] ?? 0);
      const resHeaders = Object.fromEntries(
        lines.slice(1).filter(l => l.includes(':')).map(l => [l.slice(0, l.indexOf(':')).toLowerCase(), l.slice(l.indexOf(':') + 1).trim()]),
      );
      resolve({ status, headers: resHeaders, body: rest.join('\r\n\r\n') });
    });
  });
}

test('readBody decodes gzip, x-gzip, multi-member gzip and leaves plain/identity unchanged', async () => {
  const payload = { messages: [{ role: 'user', content: 'hello gzip' }], max_tokens: 16 };
  const raw = Buffer.from(JSON.stringify(payload), 'utf8');

  assert.deepEqual(await readBody(fakeReq(raw)), payload);
  assert.deepEqual(await readBody(fakeReq(raw, { 'content-encoding': 'identity' })), payload);
  assert.deepEqual(await readBody(fakeReq(gzipSync(raw), { 'content-encoding': 'gzip' })), payload);
  assert.deepEqual(await readBody(fakeReq(gzipSync(raw), { 'content-encoding': 'x-gzip' })), payload);
  assert.deepEqual(await readBody(fakeReq(gzipSync(raw), { 'content-encoding': 'GZIP' })), payload);
  assert.deepEqual(await readBody(fakeReq(gzipSync(raw), { 'content-encoding': 'identity, gzip' })), payload);

  const mid = Math.floor(raw.length / 2);
  const multi = Buffer.concat([gzipSync(raw.subarray(0, mid)), gzipSync(raw.subarray(mid))]);
  assert.deepEqual(await readBody(fakeReq(multi, { 'content-encoding': 'gzip' })), payload);

  assert.deepEqual(await readBody(fakeReq(Buffer.alloc(0), { 'content-encoding': 'gzip' })), {});
  assert.deepEqual(await readBody(fakeReq(gzipSync(Buffer.alloc(0)), { 'content-encoding': 'gzip' })), {});
});

test('readBody rejects malformed gzip (400), invalid JSON inside gzip (400), gzip bomb (413), and unsupported encoding (415)', async () => {
  const valid = gzipSync(Buffer.from('{"ok":true}', 'utf8'));

  await assert.rejects(
    readBody(fakeReq(Buffer.from('{"ok":true}', 'utf8'), { 'content-encoding': 'gzip' })),
    err => err instanceof RequestBodyError && err.status === 400 && err.code === 'invalid_gzip',
  );
  await assert.rejects(
    readBody(fakeReq(valid.subarray(0, -4), { 'content-encoding': 'gzip' })),
    err => err instanceof RequestBodyError && err.status === 400 && err.code === 'invalid_gzip',
  );
  await assert.rejects(
    readBody(fakeReq(Buffer.concat([valid, Buffer.from('junk')]), { 'content-encoding': 'gzip' })),
    err => err instanceof RequestBodyError && err.status === 400 && err.code === 'invalid_gzip',
  );
  await assert.rejects(
    readBody(fakeReq(gzipSync(Buffer.from('not-json', 'utf8')), { 'content-encoding': 'gzip' })),
    err => err instanceof InvalidJsonError && err.status === 400 && err.code === 'invalid_json',
  );

  // Gzip bomb: small compressed input expanding past limit -> 413
  const bomb = gzipSync(Buffer.alloc(20000, 0x61));
  assert.ok(bomb.length < 500, 'bomb is small on the wire');
  await assert.rejects(
    readBody(fakeReq(bomb, { 'content-encoding': 'gzip' }), 1000),
    err => err instanceof RequestBodyError && err.status === 413 && err.code === 'request_too_large',
  );

  // Exact limit passes
  const exact = Buffer.from(`{"s":"${'a'.repeat(1000 - 8)}"}`, 'utf8');
  assert.equal(exact.length, 1000);
  const parsed = await readBody(fakeReq(gzipSync(exact), { 'content-encoding': 'gzip' }), 1000);
  assert.equal(parsed.s.length, 1000 - 8);

  // Unsupported encodings -> 415 with accept-encoding: gzip
  for (const enc of ['br', 'deflate', 'zstd', 'gzip, br', 'gzip, gzip']) {
    await assert.rejects(
      readBody(fakeReq(Buffer.from('{}', 'utf8'), { 'content-encoding': enc })),
      err => err instanceof RequestBodyError && err.status === 415 && err.code === 'unsupported_content_encoding' && err.headers?.['accept-encoding'] === 'gzip',
    );
  }
});

test('request-guard allows Content-Encoding in /v1/ CORS headers', () => {
  const guard = createRequestGuard({ port: 8791, bind: '127.0.0.1', env: {}, token: 't'.repeat(64) });
  const cors = guard.cors({ headers: { origin: 'http://localhost:3000' } }, '/v1/chat/completions');
  assert.match(cors['access-control-allow-headers'], /\bcontent-encoding\b/);
});

test('host HTTP routes accept gzipped request bodies, keep responses uncompressed, and return 400/415 properly', { timeout: 120000 }, async () => {
  const h = await startHost();
  try {
    // /api/chat/mode with gzipped JSON + Accept-Encoding: gzip -> works, response stays uncompressed
    const modeGz = gzipSync(Buffer.from(JSON.stringify({ sessionId: 'gzip-probe', mode: 'manual' }), 'utf8'));
    const ok = await rawPost(h.port, '/api/chat/mode', { 'Content-Encoding': 'gzip', 'Accept-Encoding': 'gzip, br' }, modeGz);
    assert.equal(ok.status, 200, ok.body);
    assert.equal(ok.headers['content-encoding'], undefined);

    // /v1/chat/completions with unsupported encoding -> 415 + Accept-Encoding: gzip
    const unsupported = await rawPost(h.port, '/v1/chat/completions', { 'Content-Encoding': 'br' }, Buffer.from('{}', 'utf8'));
    assert.equal(unsupported.status, 415, unsupported.body);
    assert.equal(unsupported.headers['accept-encoding'], 'gzip');
    assert.equal(JSON.parse(unsupported.body).error.code, 'unsupported_content_encoding');

    // /v1/messages with malformed gzip -> 400 Anthropic error shape
    const badGz = await rawPost(h.port, '/v1/messages', { 'Content-Encoding': 'gzip' }, Buffer.from('not-gzip', 'utf8'));
    assert.equal(badGz.status, 400, badGz.body);
    assert.equal(JSON.parse(badGz.body).type, 'error');

    // /v1/chat/completions with gzipped invalid JSON -> 400 invalid_json
    const badJson = await rawPost(h.port, '/v1/chat/completions', { 'Content-Encoding': 'gzip' }, gzipSync(Buffer.from('{bad', 'utf8')));
    assert.equal(badJson.status, 400, badJson.body);
    assert.equal(JSON.parse(badJson.body).error.code, 'invalid_json');
  } finally {
    await h.done();
  }
});
