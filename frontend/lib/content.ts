// Static interface text. No medical content: answers come only from the backend.

// Questions from the team's 30-question set (data/processed/30_questions.json),
// all answerable from the indexed WHO and PubMed documents.
export const SUGGESTED_QUESTIONS = [
  'What warning signs may indicate a heart attack, and what immediate action is recommended when these signs occur?',
  'How is hepatitis B transmitted, and how does vaccination help prevent infection?',
  'Which motor symptoms are characteristic of Parkinson disease, and how can they affect everyday activities?',
  'Which modifiable health and lifestyle factors are associated with the risk of developing dementia?',
]

export const FAQ_ITEMS = [
  {
    q: 'Where do answers come from?',
    a: 'Only from passages retrieved from a fixed set of WHO fact sheets and PubMed articles. Passages are checked for relevance before an answer is written, and every claim cites its passage as [S1], [S2]…',
  },
  {
    q: 'Why does it sometimes refuse?',
    a: 'If the documents do not contain enough evidence, STETHOSCOPE says so instead of guessing. It also refuses personal diagnosis and medication-dose requests.',
  },
  {
    q: 'Why does an answer take minutes?',
    a: 'The models run locally on the computer hosting the backend. On a CPU one answer usually takes several minutes.',
  },
  {
    q: 'Is this medical advice?',
    a: 'No. STETHOSCOPE is an educational project and does not replace a qualified healthcare professional.',
  },
]

// The backend answers in English only; no translation is performed.
export const LANGUAGES = [{ code: 'en', label: 'English only' }]

export const DISCLAIMER = 'Educational use only — not medical advice. Consult a qualified healthcare professional.'
