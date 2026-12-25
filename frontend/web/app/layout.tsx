import type { Metadata, Viewport } from "next";
import { Fraunces, Instrument_Sans, JetBrains_Mono } from "next/font/google";
import type { ReactNode } from "react";
import { Header } from "@/components/Header";
import { CurrencyProvider } from "@/components/Currency";
import "./globals.css";

const fraunces = Fraunces({ subsets: ["latin"], style: ["normal", "italic"], axes: ["opsz"], variable: "--font-fraunces" });
const instrument = Instrument_Sans({ subsets: ["latin", "latin-ext"], variable: "--font-instrument" });
const jetbrains = JetBrains_Mono({ subsets: ["latin", "latin-ext"], variable: "--font-jetbrains" });

export const metadata: Metadata = {
  title: { default: "Distill: make your agent lighter", template: "%s · Distill" },
  description:
    "Distill finds the calls in an AI agent that a small model can take over, proves it on questions the model has never seen, and only then switches them.",
};
export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3ecdf" },
    { media: "(prefers-color-scheme: dark)", color: "#16130f" },
  ],
};

// Runs before the first paint, so the page never flashes in the other theme.
const theme = `try{var t=localStorage.getItem("theme")}catch(e){}document.documentElement.dataset.theme=t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")`;

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${fraunces.variable} ${instrument.variable} ${jetbrains.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: theme }} />
      </head>
      <body>
        <a className="skip" href="#main">Skip to the page</a>
        <CurrencyProvider>
          <Header />
          <main id="main">{children}</main>
        </CurrencyProvider>
        <footer className="foot">
          <div className="wrap small">
            <p>Everything shown here is recorded or measured. The questions are made up; the agent and its calls are real.</p>
            <p><a href="https://github.com/cs-gitrp/distill">Code, results and the ledger on GitHub</a></p>
          </div>
        </footer>
      </body>
    </html>
  );
}
