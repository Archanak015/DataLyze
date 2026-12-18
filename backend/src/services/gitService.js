const axios = require('axios');
const fs = require('fs');
const path = require('path');
const { runPythonAgent } = require('./pythonAgentService');

const uploadsDir = path.join(__dirname, '..', '..', 'uploads');

if (!fs.existsSync(uploadsDir)) {
  fs.mkdirSync(uploadsDir, { recursive: true });
}

function parseGitHubRepo(input) {
  if (!input || typeof input !== 'string') return null;
  const trimmed = input.trim();

  // If raw githubusercontent URL
  const rawMatch = trimmed.match(/raw\.githubusercontent\.com\/([^\/]+)\/([^\/]+)\/([^\/]+)\/(.+)/i);
  if (rawMatch) {
    return {
      type: 'raw',
      owner: rawMatch[1],
      repo: rawMatch[2],
      branch: rawMatch[3],
      filePath: rawMatch[4],
      rawUrl: trimmed
    };
  }

  // If github.com/owner/repo/blob/branch/path
  const blobMatch = trimmed.match(/github\.com\/([^\/]+)\/([^\/]+)\/blob\/([^\/]+)\/(.+)/i);
  if (blobMatch) {
    return {
      type: 'blob',
      owner: blobMatch[1],
      repo: blobMatch[2].replace(/\.git$/, ''),
      branch: blobMatch[3],
      filePath: blobMatch[4],
      rawUrl: `https://raw.githubusercontent.com/${blobMatch[1]}/${blobMatch[2].replace(/\.git$/, '')}/${blobMatch[3]}/${blobMatch[4]}`
    };
  }

  // If github.com/owner/repo or owner/repo
  const repoMatch = trimmed.match(/(?:github\.com\/|^)([a-zA-Z0-9._-]+)\/([a-zA-Z0-9._-]+)(?:\.git|\/)?$/i);
  if (repoMatch) {
    return {
      type: 'repo',
      owner: repoMatch[1],
      repo: repoMatch[2].replace(/\.git$/, '')
    };
  }

  return null;
}

function getGitHubHeaders(token) {
  const headers = {
    'User-Agent': 'DataLyze-Agent/1.0',
    'Accept': 'application/vnd.github.v3+json'
  };
  if (token && token.trim()) {
    headers['Authorization'] = `token ${token.trim()}`;
  }
  return headers;
}

async function scanRepositoryFiles(owner, repo, branch = '', token = '') {
  const headers = getGitHubHeaders(token);
  let activeBranch = branch;

  if (!activeBranch) {
    try {
      const repoRes = await axios.get(`https://api.github.com/repos/${owner}/${repo}`, { headers });
      activeBranch = repoRes.data.default_branch || 'main';
    } catch (e) {
      activeBranch = 'main';
    }
  }

  const validExtensions = ['.csv', '.xlsx', '.xls', '.json'];
  let treeItems = [];

  try {
    const treeRes = await axios.get(
      `https://api.github.com/repos/${owner}/${repo}/git/trees/${activeBranch}?recursive=1`,
      { headers }
    );
    if (treeRes.data && treeRes.data.tree) {
      treeItems = treeRes.data.tree;
    }
  } catch (err) {
    // Fallback: try master branch if main failed
    if (activeBranch === 'main') {
      try {
        const fallbackRes = await axios.get(
          `https://api.github.com/repos/${owner}/${repo}/git/trees/master?recursive=1`,
          { headers }
        );
        activeBranch = 'master';
        treeItems = fallbackRes.data.tree || [];
      } catch (e) {
        // Fallback to root contents
        const contentsRes = await axios.get(
          `https://api.github.com/repos/${owner}/${repo}/contents`,
          { headers }
        );
        treeItems = Array.isArray(contentsRes.data) ? contentsRes.data : [];
      }
    } else {
      throw err;
    }
  }

  const dataFiles = treeItems
    .filter((item) => {
      const itemPath = item.path || item.name || '';
      const ext = path.extname(itemPath).toLowerCase();
      return validExtensions.includes(ext) && (item.type === 'blob' || item.type === 'file');
    })
    .map((item) => {
      const itemPath = item.path || item.name;
      return {
        path: itemPath,
        name: path.basename(itemPath),
        size: item.size || 0,
        extension: path.extname(itemPath).toLowerCase(),
        downloadUrl: `https://raw.githubusercontent.com/${owner}/${repo}/${activeBranch}/${itemPath}`
      };
    });

  return {
    owner,
    repo,
    branch: activeBranch,
    totalFilesFound: dataFiles.length,
    dataFiles
  };
}

async function downloadAndAnalyze(downloadUrl, originalName, token = '') {
  const headers = {};
  if (token && token.trim()) {
    headers['Authorization'] = `token ${token.trim()}`;
  }
  headers['User-Agent'] = 'DataLyze-Agent/1.0';

  const response = await axios.get(downloadUrl, {
    responseType: 'arraybuffer',
    headers
  });

  const safeName = (originalName || 'git-dataset.csv').replace(/[^a-zA-Z0-9._-]/g, '_');
  const filename = `git-${Date.now()}-${safeName}`;
  const filePath = path.join(uploadsDir, filename);

  fs.writeFileSync(filePath, Buffer.from(response.data));

  console.log(`[Git Ingestion] Downloaded ${originalName} (${response.data.length} bytes) to ${filePath}`);
  console.log('[Git Ingestion] Executing DataLyze Python Analysis Agent...');

  const analysis = await runPythonAgent(filePath);

  return {
    success: true,
    source: 'github',
    file: {
      originalName,
      filename,
      path: filePath,
      size: response.data.length,
      downloadUrl
    },
    data: {
      ...(analysis?.data || analysis),
      filePath
    }
  };
}

async function ingestCommitActivity(owner, repo, token = '') {
  const headers = getGitHubHeaders(token);

  const commitsRes = await axios.get(
    `https://api.github.com/repos/${owner}/${repo}/commits?per_page=60`,
    { headers }
  );

  const commits = commitsRes.data || [];
  if (commits.length === 0) {
    throw new Error('No commits found for repository');
  }

  // Generate structured CSV
  const headerLine = 'commit_sha,author,email,date,message,comment_count\n';
  const rows = commits.map((c) => {
    const sha = (c.sha || '').substring(0, 8);
    const author = (c.commit?.author?.name || 'Unknown').replace(/"/g, '""');
    const email = (c.commit?.author?.email || '').replace(/"/g, '""');
    const date = (c.commit?.author?.date || '').split('T')[0];
    const msg = (c.commit?.message || '').split('\n')[0].replace(/"/g, '""').substring(0, 90);
    const commentCount = c.commit?.comment_count || 0;
    return `"${sha}","${author}","${email}","${date}","${msg}",${commentCount}`;
  });

  const csvContent = headerLine + rows.join('\n');
  const filename = `git-commits-${owner}-${repo}-${Date.now()}.csv`;
  const filePath = path.join(uploadsDir, filename);

  fs.writeFileSync(filePath, csvContent, 'utf8');

  console.log(`[Git Ingestion] Created commit activity dataset with ${commits.length} records at ${filePath}`);
  console.log('[Git Ingestion] Executing DataLyze Python Analysis Agent...');

  const analysis = await runPythonAgent(filePath);

  return {
    success: true,
    source: 'github-commits',
    repo: `${owner}/${repo}`,
    file: {
      originalName: `${repo}-commits.csv`,
      filename,
      path: filePath,
      size: Buffer.byteLength(csvContent, 'utf8'),
      records: commits.length
    },
    data: {
      ...(analysis?.data || analysis),
      filePath
    }
  };
}

module.exports = {
  parseGitHubRepo,
  scanRepositoryFiles,
  downloadAndAnalyze,
  ingestCommitActivity
};
