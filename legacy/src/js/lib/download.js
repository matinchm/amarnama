/**
 * Saving generated files.
 * - On a normal web page (your own server) files are saved with a plain browser download.
 * - Inside the claude.ai artifact viewer, browser downloads are blocked; the viewer's `downloads`
 *   capability asks the person to confirm and then saves the file. It accepts a fixed set of extensions.
 */
import { CONFIG } from '../config.js';

const HOST_EXTENSIONS = new Set(['txt', 'json', 'md', 'csv', 'html', 'xlsx']);
let hostDownloads = null;          // the viewer's downloads namespace, when available

/** Look for a hosting viewer that can save files. Resolves once the answer is known (null when absent). */
export async function initDownloads() {
  try {
    const host = globalThis.claude;
    hostDownloads = host?.use ? await host.use('downloads') : null;
  } catch {
    hostDownloads = null;
  }
  return hostDownloads;
}

const isTopLevelPage = () => {
  try { return window.self === window.top; } catch { return false; }   // cross-origin parent → embedded
};

/** Whether a file with this extension can be saved here (see CONFIG.downloads). */
export function canDownload(extension) {
  if (CONFIG.downloads !== 'auto') return Boolean(CONFIG.downloads);
  if (hostDownloads) return !extension || HOST_EXTENSIONS.has(extension);
  return isTopLevelPage();
}

/**
 * Save `data` (string, ArrayBuffer or Blob) as `filename`.
 * Resolves true when saved; false when the person declined. Rejects on real failures.
 */
export async function saveFile(filename, data, mime) {
  if (hostDownloads) {
    try {
      await hostDownloads.save({ filename, data });
      return true;
    } catch (error) {
      if (error?.code === 'declined') return false;
      throw error;
    }
  }
  const blob = data instanceof Blob ? data : new Blob([data], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  return true;
}

/** File-system-safe base name (keeps Persian letters, digits and Latin). */
export const safeFileName = (text) => String(text).trim().replace(/[\\/:*?"<>|\s]+/g, '_').slice(0, 60) || 'export';
