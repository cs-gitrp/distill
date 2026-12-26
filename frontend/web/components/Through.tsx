"use client";

/**
 * One huge word that stands between the two: in front of the giant, behind the small one. Where it crosses the giant it
 * is written in navy, on the side of its head that the light falls on, so it can be read in both themes. The stage cuts the pieces along the bodies on every frame.
 */
export function Through({ children }: { children: string }) {
  return (
    <span data-through="">
      <span data-cut="ground">{children}</span>
      <span data-cut="giant" aria-hidden="true">{children}</span>
    </span>
  );
}
