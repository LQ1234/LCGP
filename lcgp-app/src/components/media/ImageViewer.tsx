"use client";

import { fileURL } from "@/lib/api";

interface Props {
  path: string;
}

export default function ImageViewer({ path }: Props) {
  const src = fileURL(path);
  return (
    <div className="w-full h-full flex items-center justify-center bg-black p-2">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={src}
        alt={path.split("/").pop() || "Image"}
        className="max-w-full max-h-full object-contain"
      />
    </div>
  );
}
