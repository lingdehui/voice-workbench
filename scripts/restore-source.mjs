import { readFile, writeFile, mkdir, rename } from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';

// Restore a pinned Git worktree through raw HTTPS when Git pack transfer stalls.
// Each byte sequence is checked against the blob ID in the existing Git tree.
const [repoArg, ownerRepo, commit] = process.argv.slice(2);
if (!repoArg || !/^[\w.-]+\/[\w.-]+$/.test(ownerRepo ?? '') || !/^[a-f0-9]{40}$/.test(commit ?? '')) {
  throw new Error('Usage: node scripts/restore-source.mjs <repository-directory> <owner/repository> <commit> [--code-only] [--keep-local] [--initialize-empty-index]');
}
const repo = path.resolve(repoArg);
const codeOnly = process.argv.includes('--code-only');
const keepLocal = process.argv.includes('--keep-local');
const initializeEmptyIndex = process.argv.includes('--initialize-empty-index');
const optionalAssets = new Set([
  'assets/IndexTTS2.mp4', 'assets/IndexTTS2_banner.png', 'assets/index2.5_video_cover.png',
  'indextts/utils/maskgct/models/codec/facodec/modules/JDC/bst.t7',
]);
const runGit = (args, input, env = {}) => {
  const result = spawnSync('git', ['-C', repo, ...args], {
    input, encoding: 'utf8', maxBuffer: 8 * 1024 * 1024, windowsHide: true,
    // Older Git may not understand GIT_NO_LAZY_FETCH; disallow protocols too.
    env: { ...process.env, ...env, GIT_NO_LAZY_FETCH: '1', GIT_ALLOW_PROTOCOL: 'none', GIT_TERMINAL_PROMPT: '0' },
  });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(result.stderr || `git exited ${result.status}`);
  return result.stdout;
};
const git = (...args) => runGit(args);
const gitPath = name => path.resolve(repo, git('rev-parse', '--git-path', name).trim());
if (git('rev-parse', 'HEAD').trim() !== commit) throw new Error('Repository HEAD does not match pinned commit');
const allEntries = git('ls-tree', '-r', '-z', commit).split('\0').filter(Boolean).map(line => {
  const match = line.match(/^(\d+) (\w+) ([a-f0-9]+)\t(.+)$/s);
  if (!match) throw new Error(`Cannot parse Git entry: ${line}`);
  return { mode: match[1], type: match[2], oid: match[3], name: match[4] };
}).filter(entry => entry.type === 'blob');
const entries = allEntries.filter(entry => !(codeOnly && optionalAssets.has(entry.name)));
const omitted = allEntries.filter(entry => codeOnly && optionalAssets.has(entry.name));
const blobId = bytes => createHash('sha1').update(`blob ${bytes.length}\0`).update(bytes).digest('hex');
// --batch-all-objects only enumerates locally stored objects, without requesting
// missing promisor blobs (unlike cat-file -e on older Git versions).
const localObjects = new Set(git('cat-file', '--batch-all-objects', '--batch-check=%(objectname)').trim().split(/\r?\n/).filter(Boolean));
async function canInitializeIndex() {
  try {
    if ((await readFile(gitPath('index'))).length === 0) return true;
  } catch (error) {
    if (error.code === 'ENOENT') return true;
    throw error;
  }
  // A valid zero-entry index may be intentional staging of every deletion.
  return initializeEmptyIndex && git('ls-files', '--stage', '-z') === '';
}
const indexWasUninitialized = await canInitializeIndex();
let next = 0, completed = 0, objectsWritten = 0;
const failures = [];
const preservedLocal = new Set();
function storeBlob(entry, bytes) {
  if (blobId(bytes) !== entry.oid) throw new Error('Git blob integrity mismatch');
  if (localObjects.has(entry.oid)) return;
  if (runGit(['hash-object', '-w', '--stdin', '--no-filters'], bytes).trim() !== entry.oid) throw new Error('Git stored an unexpected blob ID');
  localObjects.add(entry.oid);
  objectsWritten++;
}
async function restore(entry) {
  const destination = path.resolve(repo, entry.name);
  if (!destination.startsWith(repo + path.sep)) throw new Error('Git path escapes repository');
  let preserve = false;
  try {
    const existing = await readFile(destination);
    if (blobId(existing) === entry.oid) { storeBlob(entry, existing); return; }
    if (!keepLocal) throw new Error(`Preserving existing modified file: ${entry.name}`);
    preservedLocal.add(entry.name);
    preserve = true;
    if (localObjects.has(entry.oid)) return;
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  const url = `https://raw.githubusercontent.com/${ownerRepo}/${commit}/${entry.name.split('/').map(encodeURIComponent).join('/')}`;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(45000) });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const bytes = Buffer.from(await response.arrayBuffer());
      storeBlob(entry, bytes);
      if (preserve) return;
      // Preserve a file created/edited while its original was being downloaded.
      try {
        const current = await readFile(destination);
        if (blobId(current) === entry.oid) return;
        if (!keepLocal) throw new Error(`Preserving existing modified file: ${entry.name}`);
        preservedLocal.add(entry.name);
        return;
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
      await mkdir(path.dirname(destination), { recursive: true });
      const temporary = `${destination}.download`;
      await writeFile(temporary, bytes);
      await rename(temporary, destination);
      return;
    } catch (error) {
      if (attempt === 4) throw error;
      await new Promise(resolve => setTimeout(resolve, attempt * 750));
    }
  }
}
async function worker() {
  while (next < entries.length) {
    const entry = entries[next++];
    try { await restore(entry); } catch (error) { failures.push({ file: entry.name, error: String(error) }); }
    completed++;
    if (completed % 25 === 0 || completed === entries.length) console.log(`${completed}/${entries.length}; failures=${failures.length}`);
  }
}
console.log(`Restoring ${entries.length} pinned files into ${repo}`);
await Promise.all(Array.from({ length: 12 }, worker));
let indexInitialized = false;
const skippedMissing = [];
if (!failures.length) {
  try {
    git('config', '--local', 'core.sparseCheckout', 'false');
    git('config', '--local', 'core.sparseCheckoutCone', 'false');
    if (git('config', '--bool', '--default', 'false', '--get', 'extensions.worktreeConfig').trim() === 'true') {
      git('config', '--worktree', 'core.sparseCheckout', 'false');
      git('config', '--worktree', 'core.sparseCheckoutCone', 'false');
    }
    if (indexWasUninitialized && await canInitializeIndex()) {
      // read-tree without -u creates only the index; it does not overwrite files.
      const indexPath = gitPath('index');
      const temporaryIndex = `${indexPath}.source-restore-${process.pid}`;
      runGit(['read-tree', '--no-sparse-checkout', 'HEAD'], undefined, { GIT_INDEX_FILE: temporaryIndex });
      if (await canInitializeIndex()) {
        await rename(temporaryIndex, indexPath);
        indexInitialized = true;
      }
    }
    const tracked = new Set(git('ls-files', '-z').split('\0').filter(Boolean));
    const restoredTracked = entries.map(entry => entry.name).filter(name => tracked.has(name));
    if (restoredTracked.length) runGit(['update-index', '--no-skip-worktree', '-z', '--stdin'], restoredTracked.join('\0') + '\0');
    for (const entry of omitted) {
      try { await readFile(path.resolve(repo, entry.name)); } catch (error) {
        if (error.code !== 'ENOENT') throw error;
        if (tracked.has(entry.name)) skippedMissing.push(entry.name);
      }
    }
    if (skippedMissing.length) runGit(['update-index', '--skip-worktree', '-z', '--stdin'], skippedMissing.join('\0') + '\0');
    const excludePath = gitPath('info/exclude');
    let exclude = '';
    try { exclude = await readFile(excludePath, 'utf8'); } catch (error) { if (error.code !== 'ENOENT') throw error; }
    if (!exclude.split(/\r?\n/).includes('/.source-restore.json')) {
      await mkdir(path.dirname(excludePath), { recursive: true });
      await writeFile(excludePath, exclude + (exclude && !exclude.endsWith('\n') ? '\n' : '') + '/.source-restore.json\n');
    }
  } catch (error) { failures.push({ file: '[git metadata]', error: String(error) }); }
}
const report = { repository: ownerRepo, commit, files: entries.length, completed, failures, preserved_local: [...preservedLocal].sort(),
  objects_written: objectsWritten, baseline_index_initialized: indexInitialized,
  omitted_optional_assets: omitted.map(entry => entry.name), skip_worktree: skippedMissing, completed_at: new Date().toISOString() };
await writeFile(path.join(repo, '.source-restore.json'), JSON.stringify(report, null, 2));
if (failures.length) {
  console.error(JSON.stringify(failures, null, 2));
  process.exitCode = 1;
} else {
  console.log(`Source restoration complete; ${entries.length - preservedLocal.size} files matched pinned Git blobs; ${preservedLocal.size} local changes preserved; ${objectsWritten} blobs stored locally.`);
}
