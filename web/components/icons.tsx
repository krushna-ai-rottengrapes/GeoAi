import type { ReactNode } from "react";

// One set: 16px grid, 1.5 stroke, currentColor.
const PATHS: Record<string, ReactNode> = {
  overview: (
    <>
      <rect x="2" y="2" width="5" height="5" rx="1" />
      <rect x="9" y="2" width="5" height="5" rx="1" />
      <rect x="2" y="9" width="5" height="5" rx="1" />
      <rect x="9" y="9" width="5" height="5" rx="1" />
    </>
  ),
  catalog: (
    <>
      <path d="M2 4.5 8 2l6 2.5L8 7 2 4.5Z" />
      <path d="m2 8 6 2.5L14 8" />
      <path d="m2 11.5 6 2.5 6-2.5" />
    </>
  ),
  layers: (
    <>
      <path d="m8 2 6 3-6 3-6-3 6-3Z" />
      <path d="m2 8 6 3 6-3" />
    </>
  ),
  media: (
    <>
      <rect x="2" y="3" width="12" height="10" rx="1.5" />
      <circle cx="5.75" cy="6.5" r="1" />
      <path d="m14 10-3-3-6 6" />
    </>
  ),
  knowledge: (
    <>
      <path d="M3 2.5h7.5A1.5 1.5 0 0 1 12 4v9.5H4.5A1.5 1.5 0 0 1 3 12V2.5Z" />
      <path d="M12 11H4.5A1.5 1.5 0 0 0 3 12.5" />
    </>
  ),
  retrieval: (
    <>
      <circle cx="7" cy="7" r="4.5" />
      <path d="m10.5 10.5 3.5 3.5" />
    </>
  ),
  embeddings: (
    <>
      <circle cx="4" cy="4" r="1.5" />
      <circle cx="12" cy="5" r="1.5" />
      <circle cx="7" cy="12" r="1.5" />
      <path d="m5.3 4.3 5.4.5M4.8 5.3l1.5 5.4M11.3 6.3 8.2 10.9" />
    </>
  ),
  lulc: (
    <>
      <path d="M2 11.5c2-3 3.5-3 5-1.5s3 1.5 5-1.5l2-2.5" />
      <path d="M2 6c2-2.5 3.5-2.5 5-1s3 1.5 5-1" />
      <path d="M2 14h12" />
    </>
  ),
  chat: <path d="M2.5 3h11v7.5h-6L4.5 13v-2.5h-2V3Z" />,
  skills: (
    <>
      <path d="m5 5-3 3 3 3" />
      <path d="m11 5 3 3-3 3" />
      <path d="m9 3-2 10" />
    </>
  ),
  status: <path d="M1.5 8h3l2-5 3 10 2-5h3" />,
  explorer: (
    <>
      <circle cx="8" cy="8" r="6" />
      <path d="m10.5 5.5-1.2 3.8-3.8 1.2 1.2-3.8 3.8-1.2Z" />
    </>
  ),
};

export type IconName = keyof typeof PATHS;

export function Icon({ name }: { name: IconName }) {
  return (
    <svg
      viewBox="0 0 16 16"
      width="16"
      height="16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {PATHS[name]}
    </svg>
  );
}

/** The product mark: a survey crosshair inside a square frame. */
export function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <rect x="3" y="3" width="18" height="18" rx="3" />
      <path d="M12 3v5M12 16v5M3 12h5M16 12h5" />
      <circle cx="12" cy="12" r="1.5" fill="currentColor" stroke="none" />
    </svg>
  );
}
