export type Role = 'user' | 'assistant'

export interface Message {
  id: string
  role: Role
  content: string
  referenceIds?: string[]
  createdAt: string
}

export interface Conversation {
  id: string
  title: string
  date: string
  group: 'Today' | 'Yesterday' | 'Previous 7 days' | 'Older'
  messages: Message[]
}

export interface PreviewParagraph {
  text: string
  highlight?: boolean
}

export interface Reference {
  id: string
  index: number
  title: string
  authors: string
  year: number
  category: string
  type: 'Textbook' | 'Clinical guideline' | 'Review article'
  section: string
  page: number
  totalPages: number
  relevance: number
  excerpt: string
  preview: PreviewParagraph[]
}

export const REFERENCES: Reference[] = [
  {
    id: 'ref-endocrinology',
    index: 1,
    title: 'Clinical Endocrinology Handbook (Demo Edition)',
    authors: 'A. Example, B. Sample',
    year: 2021,
    category: 'Endocrinology',
    type: 'Textbook',
    section: 'Chapter 7 · Clinical Presentation of Type 2 Diabetes',
    page: 142,
    totalPages: 610,
    relevance: 0.94,
    excerpt:
      'Classic symptoms include polyuria, polydipsia and unexplained weight loss, although many patients are asymptomatic at diagnosis.',
    preview: [
      {
        text: 'Type 2 diabetes mellitus frequently develops gradually, and a large proportion of individuals are identified through routine screening rather than symptom-driven evaluation.',
      },
      {
        text: 'Classic symptoms include polyuria, polydipsia and unexplained weight loss, although many patients are asymptomatic at diagnosis.',
        highlight: true,
      },
      {
        text: 'Hyperglycaemia exceeding the renal threshold for glucose results in osmotic diuresis, which in turn drives thirst and increased fluid intake.',
      },
      {
        text: 'Fatigue, blurred vision and recurrent infections — particularly of the skin and urinary tract — are commonly reported in the months preceding diagnosis.',
        highlight: true,
      },
      {
        text: 'Clinicians should maintain a low threshold for testing in individuals with risk factors such as obesity, a family history of diabetes, or a sedentary lifestyle.',
      },
    ],
  },
  {
    id: 'ref-guideline',
    index: 2,
    title: 'Primary Care Guideline on Diabetes Screening (Sample Document)',
    authors: 'Demo Working Group',
    year: 2023,
    category: 'Clinical Guidelines',
    type: 'Clinical guideline',
    section: 'Section 3.2 · Symptoms Warranting Evaluation',
    page: 18,
    totalPages: 64,
    relevance: 0.88,
    excerpt:
      'Slow-healing wounds, peripheral tingling or numbness, and areas of darkened skin (acanthosis nigricans) should prompt glycaemic testing.',
    preview: [
      {
        text: 'This section outlines presenting features that should lead clinicians to consider laboratory testing for diabetes in adult patients.',
      },
      {
        text: 'Slow-healing wounds, peripheral tingling or numbness, and areas of darkened skin (acanthosis nigricans) should prompt glycaemic testing.',
        highlight: true,
      },
      {
        text: 'Where symptoms are present, an HbA1c or fasting plasma glucose measurement is recommended as the initial investigation.',
        highlight: true,
      },
      {
        text: 'Results should be interpreted in the context of the overall clinical picture, and confirmatory testing performed where appropriate.',
      },
    ],
  },
  {
    id: 'ref-review',
    index: 3,
    title: 'Metabolic Disease: A Narrative Review (Illustrative)',
    authors: 'C. Placeholder et al.',
    year: 2022,
    category: 'Internal Medicine',
    type: 'Review article',
    section: 'Pathophysiology · Insulin Resistance',
    page: 7,
    totalPages: 22,
    relevance: 0.81,
    excerpt:
      'Insulin resistance and progressive beta-cell dysfunction underlie the gradual onset of hyperglycaemia in type 2 diabetes.',
    preview: [
      {
        text: 'Insulin resistance and progressive beta-cell dysfunction underlie the gradual onset of hyperglycaemia in type 2 diabetes.',
        highlight: true,
      },
      {
        text: 'Because the metabolic changes accumulate slowly over years, symptoms are often mild or attributed to other causes by patients.',
        highlight: true,
      },
      {
        text: 'Lifestyle intervention remains a cornerstone of management, alongside pharmacotherapy selected according to individual patient factors.',
      },
    ],
  },
]

export const DIABETES_ANSWER = `Type 2 diabetes often develops gradually, and many people have few or no symptoms at first [1]. When symptoms do appear, the most commonly described are:

• Increased urination (polyuria) and excessive thirst (polydipsia), caused by high blood glucose drawing water through the kidneys [1]
• Fatigue and blurred vision [1]
• Unexplained weight loss, despite normal or increased appetite [1]
• Slow-healing cuts or sores and frequent skin or urinary infections [2]
• Tingling or numbness in the hands or feet [2]
• Patches of darker skin, often in the neck or armpits (acanthosis nigricans) [2]

Because these changes build up slowly through insulin resistance, they are easy to overlook [3]. If someone has these symptoms or risk factors, an HbA1c or fasting glucose test is typically recommended [2].

This is an interface demonstration — the content is illustrative and not medical advice.`

export const CONVERSATIONS: Conversation[] = [
  {
    id: 'c-diabetes',
    title: 'Symptoms of type 2 diabetes',
    date: 'Today, 10:24',
    group: 'Today',
    messages: [
      {
        id: 'm1',
        role: 'user',
        content: 'What are the common symptoms of type 2 diabetes?',
        createdAt: '10:24',
      },
      {
        id: 'm2',
        role: 'assistant',
        content: DIABETES_ANSWER,
        referenceIds: ['ref-endocrinology', 'ref-guideline', 'ref-review'],
        createdAt: '10:24',
      },
    ],
  },
  {
    id: 'c-hypertension',
    title: 'First-line hypertension management',
    date: 'Today, 08:51',
    group: 'Today',
    messages: [
      {
        id: 'h1',
        role: 'user',
        content: 'What is generally considered first-line management for hypertension?',
        createdAt: '08:51',
      },
      {
        id: 'h2',
        role: 'assistant',
        content:
          'Management usually begins with lifestyle measures such as reduced salt intake, regular physical activity and weight management [2]. Medication choice depends on individual patient factors and should follow local clinical guidance [3].\n\nThis is an interface demonstration — the content is illustrative and not medical advice.',
        referenceIds: ['ref-guideline', 'ref-review'],
        createdAt: '08:52',
      },
    ],
  },
  {
    id: 'c-hba1c',
    title: 'Interpreting HbA1c results',
    date: 'Yesterday, 16:02',
    group: 'Yesterday',
    messages: [
      {
        id: 'a1',
        role: 'user',
        content: 'How should an HbA1c result be interpreted?',
        createdAt: '16:02',
      },
      {
        id: 'a2',
        role: 'assistant',
        content:
          'HbA1c reflects average blood glucose over roughly the previous two to three months [1]. Results should always be interpreted alongside the wider clinical picture, with confirmatory testing where appropriate [2].\n\nThis is an interface demonstration — the content is illustrative and not medical advice.',
        referenceIds: ['ref-endocrinology', 'ref-guideline'],
        createdAt: '16:03',
      },
    ],
  },
  {
    id: 'c-insulin',
    title: 'Insulin resistance explained',
    date: 'Nov 22',
    group: 'Previous 7 days',
    messages: [
      {
        id: 'i1',
        role: 'user',
        content: 'Can you explain insulin resistance in simple terms?',
        createdAt: '14:10',
      },
      {
        id: 'i2',
        role: 'assistant',
        content:
          "Insulin resistance means the body's cells respond less effectively to insulin, so more insulin is needed to keep blood glucose in range [3]. Over time the pancreas may struggle to keep up, which leads to rising glucose levels [1].\n\nThis is an interface demonstration — the content is illustrative and not medical advice.",
        referenceIds: ['ref-review', 'ref-endocrinology'],
        createdAt: '14:11',
      },
    ],
  },
  {
    id: 'c-neuropathy',
    title: 'Early signs of diabetic neuropathy',
    date: 'Nov 20',
    group: 'Previous 7 days',
    messages: [
      {
        id: 'n1',
        role: 'user',
        content: 'What are early signs of diabetic neuropathy?',
        createdAt: '09:30',
      },
      {
        id: 'n2',
        role: 'assistant',
        content:
          'Early signs often include tingling, numbness or burning sensations, typically starting in the feet [2].\n\nThis is an interface demonstration — the content is illustrative and not medical advice.',
        referenceIds: ['ref-guideline'],
        createdAt: '09:31',
      },
    ],
  },
  {
    id: 'c-thyroid',
    title: 'Hypothyroidism lab markers',
    date: 'Nov 9',
    group: 'Older',
    messages: [
      {
        id: 't1',
        role: 'user',
        content: 'Which lab markers are used to assess hypothyroidism?',
        createdAt: '11:00',
      },
      {
        id: 't2',
        role: 'assistant',
        content:
          'Assessment commonly includes TSH, often followed by free T4 when TSH is abnormal [1].\n\nThis is an interface demonstration — the content is illustrative and not medical advice.',
        referenceIds: ['ref-endocrinology'],
        createdAt: '11:01',
      },
    ],
  },
]

export const SUGGESTED_QUESTIONS = [
  'What are the common symptoms of type 2 diabetes?',
  'How is HbA1c used in diagnosis?',
  'Explain insulin resistance simply',
  'Early signs of diabetic neuropathy',
]

export const FAQ_ITEMS = [
  {
    q: 'Where do answers come from?',
    a: 'Answers are generated from retrieved passages in your indexed document library and cite each source.',
  },
  {
    q: 'Can I see the original passage?',
    a: 'Yes — click any citation marker or reference card to open the highlighted passage in the preview.',
  },
  {
    q: 'Is this medical advice?',
    a: 'No. STETHOSCOPE supports research and education and does not replace professional clinical judgement.',
  },
]

export const LANGUAGES = [
  { code: 'en', label: 'English' },
  { code: 'fr', label: 'Français' },
  { code: 'ar', label: 'العربية' },
  { code: 'es', label: 'Español' },
]

export function buildMockAnswer(question: string): { content: string; referenceIds: string[] } {
  const q = question.toLowerCase()
  if (q.includes('diabet') && (q.includes('symptom') || q.includes('sign'))) {
    return {
      content: DIABETES_ANSWER,
      referenceIds: ['ref-endocrinology', 'ref-guideline', 'ref-review'],
    }
  }
  if (q.includes('hba1c') || q.includes('glucose') || q.includes('test')) {
    return {
      content:
        'HbA1c reflects average blood glucose over roughly the previous two to three months [1]. When symptoms are present, an HbA1c or fasting plasma glucose measurement is commonly used as the initial investigation, with confirmatory testing where appropriate [2].\n\nThis is a local mock response for interface demonstration — not medical advice.',
      referenceIds: ['ref-endocrinology', 'ref-guideline'],
    }
  }
  if (q.includes('insulin')) {
    return {
      content:
        'Insulin resistance and progressive beta-cell dysfunction underlie the gradual rise in blood glucose seen in type 2 diabetes [3]. Because these changes accumulate slowly, symptoms may be mild for a long time [1].\n\nThis is a local mock response for interface demonstration — not medical advice.',
      referenceIds: ['ref-review', 'ref-endocrinology'],
    }
  }
  return {
    content: `Here is a demonstration answer for: "${question}".\n\nIn the connected version, STETHOSCOPE will retrieve the most relevant passages from your indexed medical library [1], synthesise them into a concise answer [2], and attach a citation to every claim so you can verify it in the source document [3].\n\nThis is a local mock response for interface demonstration — not medical advice.`,
    referenceIds: ['ref-endocrinology', 'ref-guideline', 'ref-review'],
  }
}
