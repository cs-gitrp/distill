import type { Metadata, Viewport } from "next";
import { Anybody, Rethink_Sans } from "next/font/google";
import type { ReactNode } from "react";
import { Header } from "@/components/Header";
import { CurrencyProvider } from "@/components/Currency";
import { inr } from "@/data/runs.json";
import "./globals.css";

const loud = Anybody({ subsets: ["latin", "latin-ext"], axes: ["wdth"], variable: "--font-anybody" });
const sans = Rethink_Sans({ subsets: ["latin", "latin-ext"], variable: "--font-rethink" });

export const metadata: Metadata = {
  metadataBase: new URL("https://cs-gitrp.github.io"), // for the picture that is shown when somebody shares the address
  twitter: { card: "summary_large_image" },
  title: { default: "Distill: a small model for the small jobs", template: "%s · Distill" },
  description:
    "Distill finds the calls in an AI agent that a small model can take over, proves it on questions the model has never seen, and only then switches them.",
};
export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#b9e4c9" },
    { media: "(prefers-color-scheme: dark)", color: "#0a2a20" },
  ],
};

// Runs before the first paint, so the page never flashes in the other theme.
const theme = `try{var t=localStorage.getItem("theme")}catch(e){}document.documentElement.dataset.theme=t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")`;

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${loud.variable} ${sans.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: theme }} />
      </head>
      <body>
        <a className="skip" href="#main">Skip to the page</a>
        <CurrencyProvider inr={inr.rate}>
          <Header />
          <main id="main">{children}</main>
        </CurrencyProvider>
      </body>
    </html>
  );
}
