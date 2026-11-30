import type { Metadata } from "next";
import { Familjen_Grotesk } from "next/font/google";
import "./globals.css";
import { SiteHeader } from "@/components/SiteHeader";
import { SiteFooter } from "@/components/SiteFooter";

// One face for headings, text and figures: Familjen Grotesk, drawn by the
// Stockholm agency Familjen (SIL OFL). globals.css points --font-display and
// --font-data at it, with weight 700 for headings and tabular figures for data.
const familjen = Familjen_Grotesk({
  subsets: ["latin", "latin-ext"],
  variable: "--font-body",
  display: "swap",
});

const DESCRIPTION =
  "En AI-läsning av den svenska riksdagens språk: vad avslöjar retoriken om vem som talar?";

export const metadata: Metadata = {
  // metadataBase has to be set or Next resolves og:image against localhost, which
  // silently ships a broken preview to every platform that scrapes the page.
  metadataBase: new URL("https://maktsprak.se"),
  title: "Maktspråk / Protokollet",
  description: DESCRIPTION,
  openGraph: {
    title: "Maktspråk / Protokollet",
    description: DESCRIPTION,
    url: "https://maktsprak.se",
    siteName: "Maktspråk",
    locale: "sv_SE",
    type: "website",
    images: [{ url: "/og.png?v=2", width: 2400, height: 1260, alt: "Maktspråk" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "Maktspråk / Protokollet",
    description: DESCRIPTION,
    images: ["/og.png?v=2"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="sv"
      className={`${familjen.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <body className="min-h-full flex flex-col bg-paper text-ink font-body">
        <SiteHeader />
        {children}
        <SiteFooter />
      </body>
    </html>
  );
}
