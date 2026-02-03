export const AppView = {
  WELCOME: 'WELCOME',
  INFERENCE: 'INFERENCE',
  LOGIN: 'LOGIN'
} as const;

export type AppViewType = typeof AppView[keyof typeof AppView];

export interface FeatureProps {
  icon: React.ReactNode;
  title: string;
  description: string;
}

export interface StatusCardProps {
  label: string;
  status: string;
  icon: React.ReactNode;
  colorClass: string;
  delay: number;
}