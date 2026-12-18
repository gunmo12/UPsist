import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "UPsist | 상황에 맞는 말투 교정",
  description: "상황과 상대방에 맞춰 내 말을 더 자연스럽게 다듬어 주는 AI 말투 교정 서비스",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
