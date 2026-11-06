/** Built-in example dataset (synthetic employees) so the app opens in a working state. Persian and English versions. */
import { seededRandom } from '../lib/random.js';

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const CITY_EFFECT = [6, 1.5, 0, -1.5];

const LABELS = {
  fa: {
    header: ['کد', 'سن', 'جنسیت', 'تحصیلات_سال', 'سابقه_کار', 'شهر', 'متاهل', 'ساعت_کار_هفته', 'درآمد_میلیون', 'رضایت_شغلی', 'ارتقا', 'غیبت_روز'],
    cities: ['تهران', 'اصفهان', 'شیراز', 'تبریز'], female: 'زن', male: 'مرد', yes: 'بله', no: 'خیر',
  },
  en: {
    header: ['id', 'age', 'gender', 'education_years', 'experience', 'city', 'married', 'weekly_hours', 'income_million', 'job_satisfaction', 'promoted', 'absence_days'],
    cities: ['Tehran', 'Isfahan', 'Shiraz', 'Tabriz'], female: 'Female', male: 'Male', yes: 'Yes', no: 'No',
  },
};

/** Draw from a Poisson distribution (Knuth's method; fine for small means). */
function poisson(random, mean) {
  const limit = Math.exp(-mean);
  let k = 0, p = 1;
  do { k++; p *= random(); } while (p > limit);
  return k - 1;
}

/** @param {'fa'|'en'} language labels for headers and category values */
export function sampleRows(language = 'fa', count = 420) {
  const text = LABELS[language] ?? LABELS.fa;
  const random = seededRandom(7);
  const normal = () => {
    let u = 0, v = 0;
    while (!u) u = random();
    while (!v) v = random();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const rows = [text.header];
  for (let i = 1; i <= count; i++) {
    const age = Math.round(23 + random() * 37);
    const female = random() < 0.46;
    const education = clamp(Math.round(13 + normal() * 3), 8, 22);
    const experience = Math.max(0, Math.round((age - education - 6) * (0.7 + 0.3 * random())));
    const r = random();
    const city = r < 0.4 ? 0 : r < 0.65 ? 1 : r < 0.85 ? 2 : 3;
    const married = random() < (age > 28 ? 0.7 : 0.3);
    const hours = clamp(Math.round(40 + normal() * 6 + (female ? 0 : 2)), 20, 60);
    let income = 8 + 1.6 * education + 0.75 * experience + CITY_EFFECT[city] - (female ? 2.5 : 0) + 0.12 * (hours - 40) + normal() * 4;
    income = Math.max(6, Math.round(income * 10) / 10);
    const satisfaction = clamp(Math.round(3 + 0.05 * (income - 38) - 0.04 * (hours - 40) + normal() * 0.9), 1, 5);
    const promotionChance = 1 / (1 + Math.exp(-(-2.2 + 0.08 * experience + 0.12 * (education - 14) + 0.3 * (satisfaction - 3))));
    const promoted = random() < promotionChance ? 1 : 0;
    const absence = poisson(random, Math.exp(1.0 - 0.25 * (satisfaction - 3) + 0.02 * (hours - 40)));
    // a few missing cells make the data-quality checks visible
    rows.push([
      1000 + i, age, female ? text.female : text.male, education,
      random() < 0.04 ? null : experience, text.cities[city], married ? text.yes : text.no, hours,
      random() < 0.02 ? null : income, random() < 0.06 ? null : satisfaction, promoted, absence,
    ]);
  }
  return rows;
}
