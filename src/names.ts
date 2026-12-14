import type { Method } from './lib/al.ts';

export const NAMES: Record<Method, string> = {
  uherding: 'Uncertainty Herding',
  random: 'Random',
  margin: 'Most unsure first',
  maxherding: 'Spread out',
};

// the method's name in the paper and code, shown one click down
export const PAPER_NAMES: Record<Method, string> = {
  uherding: 'UHerding (uherding_margin)',
  random: 'Random',
  margin: 'Margin',
  maxherding: 'MaxHerding',
};

export const COLORS: Record<Method, string> = {
  uherding: '#005daa',
  random: '#7b8494',
  margin: '#e06c00',
  maxherding: '#0e9f86',
};

export const SAY: Record<Method, string> = {
  uherding: 'covers the digits the reader is still unsure about',
  random: 'labels whatever comes up',
  margin: 'labels the ones the reader is least sure of',
  maxherding: 'labels a spread of every kind of handwriting',
};
