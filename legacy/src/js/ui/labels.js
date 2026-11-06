/** Navigation structure and labels that depend on the current language. */
import { t } from '../i18n/index.js';

/** Badge variant per column type. */
export const TYPE_BADGE = {
  numeric: 'primary', ordinal: 'primary', binary: 'warning', categorical: 'warning',
  id: 'outline', text: 'outline', date: 'outline', constant: 'outline',
};

export const typeLabel = (type) => t(`type.${type}`);

/** Options for the "change variable type" select. */
export const typeOverrides = () => ['auto', 'numeric', 'ordinal', 'categorical', 'ignore'].map((v) => ({ value: v, label: t(`override.${v}`) }));

/** Editor tabs in workflow order: explore → relate → model → inspect data. */
export const TAB_IDS = ['overview', 'pair', 'regression', 'data'];
export const tabLabel = (id) => t(`tab.${id}`);
