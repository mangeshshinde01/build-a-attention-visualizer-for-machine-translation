import fs from 'node:fs';
import path from 'node:path';

export interface SentencePair {
  id: number;
  en: string;
  fr: string;
  category: string;
}

interface Subject {
  en: string;
  fr: string;
  person: '1s' | '2s' | '3s_m' | '3s_f' | '1p' | '2p' | '3p_m' | '3p_f';
  isPlural: boolean;
}

interface NounPhrase {
  en: string;
  fr: string;
  gender: 'm' | 'f';
  plural: boolean;
  startsVowel?: boolean;
}

interface VerbEntry {
  enBase: string;
  en3s: string;
  enPast: string;
  enPresPart?: string;
  frInf: string;
  frPres: Record<Subject['person'], string>;
  frPastPart: string;
  aux: 'avoir';
  allowsObj: boolean;
  objCategories: string[];
}

interface Adjective {
  en: string;
  frM: string;
  frF: string;
  frMP: string;
  frFP: string;
  preNominal?: boolean;
}

const SUBJECTS: Subject[] = [
  { en: 'i', fr: 'je', person: '1s', isPlural: false },
  { en: 'you', fr: 'tu', person: '2s', isPlural: false },
  { en: 'he', fr: 'il', person: '3s_m', isPlural: false },
  { en: 'she', fr: 'elle', person: '3s_f', isPlural: false },
  { en: 'we', fr: 'nous', person: '1p', isPlural: true },
  { en: 'they', fr: 'ils', person: '3p_m', isPlural: true },
  { en: 'the boy', fr: 'le garçon', person: '3s_m', isPlural: false },
  { en: 'the girl', fr: 'la fille', person: '3s_f', isPlural: false },
  { en: 'my friend', fr: 'mon ami', person: '3s_m', isPlural: false },
  { en: 'the teacher', fr: 'le professeur', person: '3s_m', isPlural: false },
  { en: 'the student', fr: "l' étudiant", person: '3s_m', isPlural: false },
  { en: 'the woman', fr: 'la femme', person: '3s_f', isPlural: false },
  { en: 'the man', fr: "l' homme", person: '3s_m', isPlural: false },
  { en: 'our neighbor', fr: 'notre voisin', person: '3s_m', isPlural: false },
];

const ADJECTIVES: Adjective[] = [
  { en: 'red', frM: 'rouge', frF: 'rouge', frMP: 'rouges', frFP: 'rouges' },
  { en: 'blue', frM: 'bleu', frF: 'bleue', frMP: 'bleus', frFP: 'bleues' },
  { en: 'green', frM: 'vert', frF: 'verte', frMP: 'verts', frFP: 'vertes' },
  { en: 'black', frM: 'noir', frF: 'noire', frMP: 'noirs', frFP: 'noires' },
  { en: 'white', frM: 'blanc', frF: 'blanche', frMP: 'blancs', frFP: 'blanches' },
  { en: 'yellow', frM: 'jaune', frF: 'jaune', frMP: 'jaunes', frFP: 'jaunes' },
  { en: 'small', frM: 'petit', frF: 'petite', frMP: 'petits', frFP: 'petites', preNominal: true },
  { en: 'big', frM: 'grand', frF: 'grande', frMP: 'grands', frFP: 'grandes', preNominal: true },
  { en: 'old', frM: 'vieux', frF: 'vieille', frMP: 'vieux', frFP: 'vieilles', preNominal: true },
  { en: 'new', frM: 'nouveau', frF: 'nouvelle', frMP: 'nouveaux', frFP: 'nouvelles', preNominal: true },
  { en: 'good', frM: 'bon', frF: 'bonne', frMP: 'bons', frFP: 'bonnes', preNominal: true },
  { en: 'quiet', frM: 'calme', frF: 'calme', frMP: 'calmes', frFP: 'calmes' },
  { en: 'fast', frM: 'rapide', frF: 'rapide', frMP: 'rapides', frFP: 'rapides' },
  { en: 'cold', frM: 'froid', frF: 'froide', frMP: 'froids', frFP: 'froides' },
  { en: 'hot', frM: 'chaud', frF: 'chaude', frMP: 'chauds', frFP: 'chaudes' },
  { en: 'interesting', frM: 'intéressant', frF: 'intéressante', frMP: 'intéressants', frFP: 'intéressantes' },
];

interface BaseNoun {
  en: string;
  enPl: string;
  fr: string;
  frPl: string;
  gender: 'm' | 'f';
  startsVowel?: boolean;
  category: string;
}

const NOUNS: BaseNoun[] = [
  { en: 'book', enPl: 'books', fr: 'livre', frPl: 'livres', gender: 'm', category: 'study' },
  { en: 'letter', enPl: 'letters', fr: 'lettre', frPl: 'lettres', gender: 'f', category: 'study' },
  { en: 'notebook', enPl: 'notebooks', fr: 'cahier', frPl: 'cahiers', gender: 'm', category: 'study' },
  { en: 'article', enPl: 'articles', fr: 'article', frPl: 'articles', gender: 'm', startsVowel: true, category: 'study' },
  { en: 'story', enPl: 'stories', fr: 'histoire', frPl: 'histoires', gender: 'f', startsVowel: true, category: 'study' },
  { en: 'coffee', enPl: 'coffees', fr: 'café', frPl: 'cafés', gender: 'm', category: 'drink' },
  { en: 'tea', enPl: 'teas', fr: 'thé', frPl: 'thés', gender: 'm', category: 'drink' },
  { en: 'water', enPl: 'waters', fr: 'eau', frPl: 'eaux', gender: 'f', startsVowel: true, category: 'drink' },
  { en: 'juice', enPl: 'juices', fr: 'jus', frPl: 'jus', gender: 'm', category: 'drink' },
  { en: 'milk', enPl: 'milks', fr: 'lait', frPl: 'laits', gender: 'm', category: 'drink' },
  { en: 'apple', enPl: 'apples', fr: 'pomme', frPl: 'pommes', gender: 'f', category: 'food' },
  { en: 'bread', enPl: 'breads', fr: 'pain', frPl: 'pains', gender: 'm', category: 'food' },
  { en: 'cake', enPl: 'cakes', fr: 'gâteau', frPl: 'gâteaux', gender: 'm', category: 'food' },
  { en: 'soup', enPl: 'soups', fr: 'soupe', frPl: 'soupes', gender: 'f', category: 'food' },
  { en: 'salad', enPl: 'salads', fr: 'salade', frPl: 'salades', gender: 'f', category: 'food' },
  { en: 'cat', enPl: 'cats', fr: 'chat', frPl: 'chats', gender: 'm', category: 'animal' },
  { en: 'dog', enPl: 'dogs', fr: 'chien', frPl: 'chiens', gender: 'm', category: 'animal' },
  { en: 'bird', enPl: 'birds', fr: 'oiseau', frPl: 'oiseaux', gender: 'm', startsVowel: true, category: 'animal' },
  { en: 'car', enPl: 'cars', fr: 'voiture', frPl: 'voitures', gender: 'f', category: 'object' },
  { en: 'house', enPl: 'houses', fr: 'maison', frPl: 'maisons', gender: 'f', category: 'place' },
  { en: 'train', enPl: 'trains', fr: 'train', frPl: 'trains', gender: 'm', category: 'object' },
  { en: 'key', enPl: 'keys', fr: 'clé', frPl: 'clés', gender: 'f', category: 'object' },
  { en: 'bag', enPl: 'bags', fr: 'sac', frPl: 'sacs', gender: 'm', category: 'object' },
  { en: 'phone', enPl: 'phones', fr: 'téléphone', frPl: 'téléphones', gender: 'm', category: 'object' },
  { en: 'table', enPl: 'tables', fr: 'table', frPl: 'tables', gender: 'f', category: 'object' },
  { en: 'music', enPl: 'musics', fr: 'musique', frPl: 'musiques', gender: 'f', category: 'media' },
  { en: 'film', enPl: 'films', fr: 'film', frPl: 'films', gender: 'm', category: 'media' },
  { en: 'song', enPl: 'songs', fr: 'chanson', frPl: 'chansons', gender: 'f', category: 'media' },
  { en: 'language', enPl: 'languages', fr: 'langue', frPl: 'langues', gender: 'f', category: 'study' },
  { en: 'garden', enPl: 'gardens', fr: 'jardin', frPl: 'jardins', gender: 'm', category: 'place' },
  { en: 'library', enPl: 'libraries', fr: 'bibliothèque', frPl: 'bibliothèques', gender: 'f', category: 'place' },
  { en: 'station', enPl: 'stations', fr: 'gare', frPl: 'gares', gender: 'f', category: 'place' },
  { en: 'city', enPl: 'cities', fr: 'ville', frPl: 'villes', gender: 'f', category: 'place' },
  { en: 'museum', enPl: 'museums', fr: 'musée', frPl: 'musées', gender: 'm', category: 'place' },
];

const VERBS: VerbEntry[] = [
  {
    enBase: 'read',
    en3s: 'reads',
    enPast: 'read',
    frInf: 'lire',
    frPres: { '1s': 'lis', '2s': 'lis', '3s_m': 'lit', '3s_f': 'lit', '1p': 'lisons', '2p': 'lisez', '3p_m': 'lisent', '3p_f': 'lisent' },
    frPastPart: 'lu',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['study'],
  },
  {
    enBase: 'write',
    en3s: 'writes',
    enPast: 'wrote',
    frInf: 'écrire',
    frPres: { '1s': 'écris', '2s': 'écris', '3s_m': 'écrit', '3s_f': 'écrit', '1p': 'écrivons', '2p': 'écrivez', '3p_m': 'écrivent', '3p_f': 'écrivent' },
    frPastPart: 'écrit',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['study'],
  },
  {
    enBase: 'buy',
    en3s: 'buys',
    enPast: 'bought',
    frInf: 'acheter',
    frPres: { '1s': 'achète', '2s': 'achètes', '3s_m': 'achète', '3s_f': 'achète', '1p': 'achetons', '2p': 'achetez', '3p_m': 'achètent', '3p_f': 'achètent' },
    frPastPart: 'acheté',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['study', 'food', 'object', 'drink'],
  },
  {
    enBase: 'like',
    en3s: 'likes',
    enPast: 'liked',
    frInf: 'aimer',
    frPres: { '1s': 'aime', '2s': 'aimes', '3s_m': 'aime', '3s_f': 'aime', '1p': 'aimons', '2p': 'aimez', '3p_m': 'aiment', '3p_f': 'aiment' },
    frPastPart: 'aimé',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['study', 'food', 'drink', 'animal', 'media', 'place'],
  },
  {
    enBase: 'want',
    en3s: 'wants',
    enPast: 'wanted',
    frInf: 'vouloir',
    frPres: { '1s': 'veux', '2s': 'veux', '3s_m': 'veut', '3s_f': 'veut', '1p': 'voulons', '2p': 'voulez', '3p_m': 'veulent', '3p_f': 'veulent' },
    frPastPart: 'voulu',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['food', 'drink', 'object', 'study'],
  },
  {
    enBase: 'drink',
    en3s: 'drinks',
    enPast: 'drank',
    frInf: 'boire',
    frPres: { '1s': 'bois', '2s': 'bois', '3s_m': 'boit', '3s_f': 'boit', '1p': 'buvons', '2p': 'buvez', '3p_m': 'boivent', '3p_f': 'boivent' },
    frPastPart: 'bu',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['drink'],
  },
  {
    enBase: 'eat',
    en3s: 'eats',
    enPast: 'ate',
    frInf: 'manger',
    frPres: { '1s': 'mange', '2s': 'manges', '3s_m': 'mange', '3s_f': 'mange', '1p': 'mangeons', '2p': 'mangez', '3p_m': 'mangent', '3p_f': 'mangent' },
    frPastPart: 'mangé',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['food'],
  },
  {
    enBase: 'see',
    en3s: 'sees',
    enPast: 'saw',
    frInf: 'voir',
    frPres: { '1s': 'vois', '2s': 'vois', '3s_m': 'voit', '3s_f': 'voit', '1p': 'voyons', '2p': 'voyez', '3p_m': 'voient', '3p_f': 'voient' },
    frPastPart: 'vu',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['animal', 'object', 'place', 'media'],
  },
  {
    enBase: 'find',
    en3s: 'finds',
    enPast: 'found',
    frInf: 'trouver',
    frPres: { '1s': 'trouve', '2s': 'trouves', '3s_m': 'trouve', '3s_f': 'trouve', '1p': 'trouvons', '2p': 'trouvez', '3p_m': 'trouvent', '3p_f': 'trouvent' },
    frPastPart: 'trouvé',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['object', 'study', 'place', 'animal'],
  },
  {
    enBase: 'visit',
    en3s: 'visits',
    enPast: 'visited',
    frInf: 'visiter',
    frPres: { '1s': 'visite', '2s': 'visites', '3s_m': 'visite', '3s_f': 'visite', '1p': 'visitons', '2p': 'visitez', '3p_m': 'visitent', '3p_f': 'visitent' },
    frPastPart: 'visité',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['place'],
  },
  {
    enBase: 'listen to',
    en3s: 'listens to',
    enPast: 'listened to',
    frInf: 'écouter',
    frPres: { '1s': 'écoute', '2s': 'écoutes', '3s_m': 'écoute', '3s_f': 'écoute', '1p': 'écoutons', '2p': 'écoutez', '3p_m': 'écoutent', '3p_f': 'écoutent' },
    frPastPart: 'écouté',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['media'],
  },
  {
    enBase: 'watch',
    en3s: 'watches',
    enPast: 'watched',
    frInf: 'regarder',
    frPres: { '1s': 'regarde', '2s': 'regardes', '3s_m': 'regarde', '3s_f': 'regarde', '1p': 'regardons', '2p': 'regardez', '3p_m': 'regardent', '3p_f': 'regardent' },
    frPastPart: 'regardé',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['media', 'animal', 'place'],
  },
  {
    enBase: 'bring',
    en3s: 'brings',
    enPast: 'brought',
    frInf: 'apporter',
    frPres: { '1s': 'apporte', '2s': 'apportes', '3s_m': 'apporte', '3s_f': 'apporte', '1p': 'apportons', '2p': 'apportez', '3p_m': 'apportent', '3p_f': 'apportent' },
    frPastPart: 'apporté',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['food', 'drink', 'study', 'object'],
  },
  {
    enBase: 'study',
    en3s: 'studies',
    enPast: 'studied',
    frInf: 'étudier',
    frPres: { '1s': 'étudie', '2s': 'étudies', '3s_m': 'étudie', '3s_f': 'étudie', '1p': 'étudions', '2p': 'étudiez', '3p_m': 'étudient', '3p_f': 'étudient' },
    frPastPart: 'étudié',
    aux: 'avoir',
    allowsObj: true,
    objCategories: ['study'],
  },
];

const TIME_MODIFIERS = [
  { en: '', fr: '' },
  { en: 'today', fr: "aujourd'hui" },
  { en: 'every morning', fr: 'chaque matin' },
  { en: 'every evening', fr: 'chaque soir' },
  { en: 'now', fr: 'maintenant' },
  { en: 'often', fr: 'souvent' },
  { en: 'sometimes', fr: 'parfois' },
  { en: 'always', fr: 'toujours' },
];

const PAST_TIME_MODIFIERS = [
  { en: '', fr: '' },
  { en: 'yesterday', fr: 'hier' },
  { en: 'this morning', fr: 'ce matin' },
  { en: 'last night', fr: 'hier soir' },
];

const AVOIR_PRES: Record<Subject['person'], string> = {
  '1s': 'ai',
  '2s': 'as',
  '3s_m': 'a',
  '3s_f': 'a',
  '1p': 'avons',
  '2p': 'avez',
  '3p_m': 'ont',
  '3p_f': 'ont',
};

const MODALS = [
  {
    en: 'want to',
    en3s: 'wants to',
    frInf: 'vouloir',
    frPres: { '1s': 'veux', '2s': 'veux', '3s_m': 'veut', '3s_f': 'veut', '1p': 'voulons', '2p': 'voulez', '3p_m': 'veulent', '3p_f': 'veulent' },
  },
  {
    en: 'can',
    en3s: 'can',
    frInf: 'pouvoir',
    frPres: { '1s': 'peux', '2s': 'peux', '3s_m': 'peut', '3s_f': 'peut', '1p': 'pouvons', '2p': 'pouvez', '3p_m': 'peuvent', '3p_f': 'peuvent' },
  },
  {
    en: 'must',
    en3s: 'must',
    frInf: 'devoir',
    frPres: { '1s': 'dois', '2s': 'dois', '3s_m': 'doit', '3s_f': 'doit', '1p': 'devons', '2p': 'devez', '3p_m': 'doivent', '3p_f': 'doivent' },
  },
  {
    en: 'like to',
    en3s: 'likes to',
    frInf: 'aimer',
    frPres: { '1s': 'aime', '2s': 'aimes', '3s_m': 'aime', '3s_f': 'aime', '1p': 'aimons', '2p': 'aimez', '3p_m': 'aiment', '3p_f': 'aiment' },
  },
];

function startsWithVowelSound(word: string): boolean {
  return /^[aeiouéèêàâîôùûh]/i.test(word);
}

function formatFrSubjectVerb(frSubj: string, frVerb: string): string {
  if (frSubj === 'je' && startsWithVowelSound(frVerb)) {
    return `j' ${frVerb}`;
  }
  return `${frSubj} ${frVerb}`;
}

function buildNounPhrase(
  noun: BaseNoun,
  detType: 'def' | 'indef' | 'poss_my',
  adj?: Adjective,
  plural = false
): NounPhrase {
  const enNoun = plural ? noun.enPl : noun.en;
  const frNoun = plural ? noun.frPl : noun.fr;

  let enDet = '';
  if (detType === 'def') enDet = 'the';
  else if (detType === 'indef') {
    if (plural) enDet = 'some';
    else enDet = /^[aeiou]/i.test(adj ? adj.en : enNoun) ? 'an' : 'a';
  } else {
    enDet = 'my';
  }

  const en = adj ? `${enDet} ${adj.en} ${enNoun}` : `${enDet} ${enNoun}`;

  let frAdj = '';
  if (adj) {
    if (plural) frAdj = noun.gender === 'm' ? adj.frMP : adj.frFP;
    else frAdj = noun.gender === 'm' ? adj.frM : adj.frF;
  }

  let frBody = '';
  let startsVowel = false;
  if (adj && adj.preNominal) {
    frBody = `${frAdj} ${frNoun}`;
    startsVowel = startsWithVowelSound(frAdj);
  } else if (adj) {
    frBody = `${frNoun} ${frAdj}`;
    startsVowel = Boolean(noun.startsVowel);
  } else {
    frBody = frNoun;
    startsVowel = Boolean(noun.startsVowel);
  }

  let frDet = '';
  if (detType === 'def') {
    if (plural) frDet = 'les';
    else if (startsVowel) frDet = "l'";
    else frDet = noun.gender === 'm' ? 'le' : 'la';
  } else if (detType === 'indef') {
    if (plural) frDet = 'des';
    else frDet = noun.gender === 'm' ? 'un' : 'une';
  } else {
    if (plural) frDet = 'mes';
    else if (noun.gender === 'f' && !startsVowel) frDet = 'ma';
    else frDet = 'mon';
  }

  return {
    en,
    fr: `${frDet} ${frBody}`,
    gender: noun.gender,
    plural,
    startsVowel,
  };
}

function normalizeSentence(s: string): string {
  return s
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim();
}

function isValidAdjForNoun(adj: Adjective, noun: BaseNoun): boolean {
  if (['hot', 'cold'].includes(adj.en) && !['drink', 'food', 'place'].includes(noun.category)) {
    return false;
  }
  if (['fast'].includes(adj.en) && !['object', 'animal'].includes(noun.category)) {
    return false;
  }
  if (['interesting'].includes(adj.en) && !['study', 'media', 'place'].includes(noun.category)) {
    return false;
  }
  if (['quiet'].includes(adj.en) && !['place', 'animal'].includes(noun.category)) {
    return false;
  }
  return true;
}

const CURATED_PAIRS: Array<{ en: string; fr: string; category: string }> = [
  { en: 'hello , how are you ?', fr: 'bonjour , comment allez vous ?', category: 'greeting' },
  { en: 'good morning my friend .', fr: 'bonjour mon ami .', category: 'greeting' },
  { en: 'thank you very much .', fr: 'merci beaucoup .', category: 'greeting' },
  { en: 'i speak a little french .', fr: 'je parle un peu français .', category: 'conversation' },
  { en: 'she does not speak french .', fr: 'elle ne parle pas français .', category: 'negation' },
  { en: 'we are learning a new language .', fr: 'nous apprenons une nouvelle langue .', category: 'study' },
  { en: 'where is the train station ?', fr: 'où est la gare ?', category: 'question' },
  { en: 'the black cat sleeps on the table .', fr: 'le chat noir dort sur la table .', category: 'reordering' },
  { en: 'i want a hot coffee please .', fr: 'je veux un café chaud s il vous plaît .', category: 'food' },
  { en: 'they have visited the old museum .', fr: 'ils ont visité le vieux musée .', category: 'past' },
  { en: 'my friend reads an interesting book .', fr: 'mon ami lit un livre intéressant .', category: 'reordering' },
  { en: 'do you like the blue house ?', fr: 'aimes tu la maison bleue ?', category: 'question' },
  { en: 'he did not buy the red car .', fr: "il n' a pas acheté la voiture rouge .", category: 'negation' },
  { en: 'we must finish this work today .', fr: "nous devons finir ce travail aujourd'hui .", category: 'modal' },
  { en: 'she drinks cold water every morning .', fr: 'elle boit de l eau froide chaque matin .', category: 'habit' },
  { en: 'see you tomorrow morning .', fr: 'à demain matin .', category: 'greeting' },
  { en: 'i understand your question clearly .', fr: 'je comprends clairement votre question .', category: 'conversation' },
  { en: 'the small dog runs in the garden .', fr: 'le petit chien court dans le jardin .', category: 'reordering' },
];

export function generateParallelCorpus(targetCount = 12500): SentencePair[] {
  const seen = new Set<string>();
  const pairs: SentencePair[] = [];

  const addPair = (enRaw: string, frRaw: string, category: string) => {
    const en = normalizeSentence(enRaw);
    const fr = normalizeSentence(frRaw);
    const key = `${en}|||${fr}`;
    if (!seen.has(key)) {
      seen.add(key);
      pairs.push({ id: pairs.length + 1, en, fr, category });
    }
  };

  for (const item of CURATED_PAIRS) {
    addPair(item.en, item.fr, item.category);
  }

  // Deterministic seeded PRNG so corpus is identical across runs
  let seed = 421337;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const pick = <T,>(arr: T[]): T => arr[Math.floor(rand() * arr.length)];

  // Pre-build compatible (verb, noun) pairs
  const verbNounPairs: Array<{ verb: VerbEntry; noun: BaseNoun }> = [];
  for (const verb of VERBS) {
    for (const noun of NOUNS) {
      if (verb.objCategories.includes(noun.category)) {
        verbNounPairs.push({ verb, noun });
      }
    }
  }

  // 1. Present simple affirmative & adjective-noun reordering
  // 2. Negation circumfix (do not / does not -> ne ... pas)
  // 3. Compound past (have/has + past participle -> ai/a/avons + pp)
  // 4. Modal + infinitive (want to / can / must -> veux/peux/dois + inf)
  // 5. Yes/No questions (do/does ... ? -> est-ce que ... ?)
  // 6. Location prepositional sentences (in/near/at the place)
  const places = NOUNS.filter((n) => n.category === 'place');

  let attempts = 0;
  while (pairs.length < targetCount && attempts < targetCount * 8) {
    attempts++;
    const subj = pick(SUBJECTS);
    const { verb, noun } = pick(verbNounPairs);
    const useAdj = rand() < 0.65;
    const validAdjs = ADJECTIVES.filter((a) => isValidAdjForNoun(a, noun));
    const adj = useAdj && validAdjs.length > 0 ? pick(validAdjs) : undefined;
    const detType = pick<'def' | 'indef' | 'poss_my'>(['def', 'indef', 'poss_my']);
    const plural = rand() < 0.28;
    const obj = buildNounPhrase(noun, detType, adj, plural);

    const is3s = subj.person === '3s_m' || subj.person === '3s_f';
    const modeRoll = rand();

    if (modeRoll < 0.28) {
      // Present Affirmative (+ optional time modifier)
      const mod = rand() < 0.45 ? pick(TIME_MODIFIERS) : { en: '', fr: '' };
      const enVerb = is3s ? verb.en3s : verb.enBase;
      const frSubjVerb = formatFrSubjectVerb(subj.fr, verb.frPres[subj.person]);
      const enSent = `${subj.en} ${enVerb} ${obj.en}${mod.en ? ' ' + mod.en : ''} .`;
      const frSent = `${frSubjVerb} ${obj.fr}${mod.fr ? ' ' + mod.fr : ''} .`;
      addPair(enSent, frSent, adj ? 'reordering' : 'present');
    } else if (modeRoll < 0.48) {
      // Negation circumfix (ne ... pas)
      const mod = rand() < 0.35 ? pick(TIME_MODIFIERS) : { en: '', fr: '' };
      const enAux = is3s ? 'does not' : 'do not';
      const frVerb = verb.frPres[subj.person];
      const negLead = startsWithVowelSound(frVerb) ? "n'" : 'ne';
      const enSent = `${subj.en} ${enAux} ${verb.enBase} ${obj.en}${mod.en ? ' ' + mod.en : ''} .`;
      const frSent = `${subj.fr} ${negLead} ${frVerb} pas ${obj.fr}${mod.fr ? ' ' + mod.fr : ''} .`;
      addPair(enSent, frSent, 'negation');
    } else if (modeRoll < 0.68) {
      // Compound Past (Passé Composé)
      const mod = rand() < 0.45 ? pick(PAST_TIME_MODIFIERS) : { en: '', fr: '' };
      const auxFr = AVOIR_PRES[subj.person];
      const frSubjAux = formatFrSubjectVerb(subj.fr, auxFr);
      const isNegPast = rand() < 0.25;
      if (isNegPast) {
        const negLead = startsWithVowelSound(auxFr) ? "n'" : 'ne';
        const enSent = `${subj.en} did not ${verb.enBase} ${obj.en}${mod.en ? ' ' + mod.en : ''} .`;
        const frSent = `${subj.fr} ${negLead} ${auxFr} pas ${verb.frPastPart} ${obj.fr}${mod.fr ? ' ' + mod.fr : ''} .`;
        addPair(enSent, frSent, 'negation_past');
      } else {
        const enSent = `${subj.en} ${verb.enPast} ${obj.en}${mod.en ? ' ' + mod.en : ''} .`;
        const frSent = `${frSubjAux} ${verb.frPastPart} ${obj.fr}${mod.fr ? ' ' + mod.fr : ''} .`;
        addPair(enSent, frSent, 'past');
      }
    } else if (modeRoll < 0.84) {
      // Modal + Infinitive
      const modal = pick(MODALS);
      const enModal = is3s ? modal.en3s : modal.en;
      const frModal = modal.frPres[subj.person];
      const frSubjModal = formatFrSubjectVerb(subj.fr, frModal);
      const enSent = `${subj.en} ${enModal} ${verb.enBase} ${obj.en} .`;
      const frSent = `${frSubjModal} ${verb.frInf} ${obj.fr} .`;
      addPair(enSent, frSent, 'modal');
    } else if (modeRoll < 0.94) {
      // Yes/No Questions
      const pronounSubj = subj.person === '1s' || subj.person === '2s' || subj.person === '3s_m' || subj.person === '3s_f' || subj.person === '1p' || subj.person === '3p_m';
      if (pronounSubj) {
        const enAux = is3s ? 'does' : 'do';
        const frLead = startsWithVowelSound(subj.fr) ? "est-ce qu'" : 'est-ce que';
        const enSent = `${enAux} ${subj.en} ${verb.enBase} ${obj.en} ?`;
        const frSent = `${frLead} ${subj.fr} ${verb.frPres[subj.person]} ${obj.fr} ?`;
        addPair(enSent, frSent, 'question');
      }
    } else {
      // Spatial / Prepositional phrase
      const place = pick(places);
      const placeAdj = rand() < 0.5 ? pick(ADJECTIVES.filter((a) => isValidAdjForNoun(a, place))) : undefined;
      const placeNp = buildNounPhrase(place, 'def', placeAdj, false);
      const enVerb = is3s ? verb.en3s : verb.enBase;
      const frSubjVerb = formatFrSubjectVerb(subj.fr, verb.frPres[subj.person]);
      const enSent = `${subj.en} ${enVerb} ${obj.en} in ${placeNp.en} .`;
      const frSent = `${frSubjVerb} ${obj.fr} dans ${placeNp.fr} .`;
      addPair(enSent, frSent, 'prepositional');
    }
  }

  return pairs;
}

export function ensureCorpusFile(outputPath = path.resolve(process.cwd(), 'data/corpus.json')): SentencePair[] {
  if (fs.existsSync(outputPath)) {
    const raw = fs.readFileSync(outputPath, 'utf-8');
    const parsed = JSON.parse(raw) as SentencePair[];
    if (Array.isArray(parsed) && parsed.length >= 10000) {
      return parsed;
    }
  }
  const pairs = generateParallelCorpus(12500);
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(outputPath, JSON.stringify(pairs));
  return pairs;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const pairs = ensureCorpusFile();
  console.log(`Generated ${pairs.length} parallel EN-FR sentence pairs.`);
}
