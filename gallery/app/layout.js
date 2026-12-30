import { Fira_Sans, Fira_Code } from "next/font/google";
import "./globals.css";

const firaSans = Fira_Sans({
  weight: ["400", "500", "600", "700"],
  subsets: ["latin"],
  variable: "--font-body",
});

const firaCode = Fira_Code({
  weight: ["500", "600"],
  subsets: ["latin"],
  variable: "--font-num",
});

export const metadata = {
  title: "Volley Vision",
  description: "Rally gallery and touch-annotated clip player",
};

// viewportFit: "cover" matches tools/ball3d_viewer.html's own meta - the 3D view can go edge to
// edge behind an iPhone notch in fullscreen instead of leaving a safe-area bar.
export const viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${firaSans.variable} ${firaCode.variable}`}>
      <body>{children}</body>
    </html>
  );
}
