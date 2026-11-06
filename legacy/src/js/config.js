/**
 * Deployment settings. Edit these when hosting the app on your own server.
 */
export const CONFIG = {
  /**
   * File downloads (Excel, CSV, LaTeX, report).
   *   'auto'  → offered when the app runs as a normal web page; hidden inside sandboxed/embedded frames,
   *             where browsers silently block downloads (the copy buttons still work there).
   *   true / false → force on or off.
   */
  downloads: 'auto',

  /** Datasets with more rows than this fit models after a "computing" state is painted. */
  asyncRowLimit: 20000,
};
