"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BrandMark, Icon, type IconName } from "@/components/icons";

type NavLink = { href: string; label: string; icon: IconName };

const groups: { label?: string; links: NavLink[] }[] = [
  { links: [{ href: "/", label: "Overview", icon: "overview" }] },
  {
    label: "Data",
    links: [
      { href: "/catalog", label: "Catalog", icon: "catalog" },
      { href: "/layers", label: "Layers", icon: "layers" },
      { href: "/media", label: "Media", icon: "media" },
      { href: "/gkb", label: "Knowledge", icon: "knowledge" },
      { href: "/retrieval", label: "Retrieval", icon: "retrieval" },
      { href: "/embeddings", label: "Embeddings", icon: "embeddings" },
    ],
  },
  { label: "Compute", links: [{ href: "/lulc", label: "Land cover", icon: "lulc" }] },
  {
    label: "Assistant",
    links: [
      { href: "/chat", label: "Chat", icon: "chat" },
      { href: "/skills", label: "Skills and tools", icon: "skills" },
    ],
  },
  {
    label: "System",
    links: [
      { href: "/status", label: "Status", icon: "status" },
      { href: "/explorer", label: "API explorer", icon: "explorer" },
    ],
  },
];

export function Sidebar() {
  const pathname = usePathname();
  return (
    <aside className="sidebar">
      <Link href="/" className="brand">
        <BrandMark />
        <strong>VistaFlow</strong>
      </Link>
      <nav>
        {groups.map((group, index) => (
          <div className="nav-group" key={group.label || index}>
            {group.label ? <div className="nav-label">{group.label}</div> : null}
            {group.links.map((link) => {
              const active = link.href === "/" ? pathname === "/" : pathname.startsWith(link.href);
              return (
                <Link
                  key={link.href}
                  href={link.href}
                  className={active ? "nav-link active" : "nav-link"}
                  aria-current={active ? "page" : undefined}
                >
                  <Icon name={link.icon} />
                  {link.label}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>
      <div className="sidebar-foot">
        <a href="http://127.0.0.1:8101/docs" target="_blank" rel="noreferrer">
          GeoNeMo API reference
        </a>
        <span className="mono">127.0.0.1:8101</span>
      </div>
    </aside>
  );
}
