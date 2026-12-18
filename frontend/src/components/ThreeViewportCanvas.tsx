import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TransformControls } from "three/examples/jsm/controls/TransformControls.js";
import type { ViewportStateDTO } from "../api/types";

interface ThreeViewportCanvasProps {
  viewport: ViewportStateDTO | null;
  selectedEffectorKey: string | null;
  showMeshes: boolean;
  showWireframe: boolean;
  showSkeleton: boolean;
  showCom: boolean;
  showSockets: boolean;
  showFrustum: boolean;
  snapCameraTrigger: number;
  onSelectEffector: (key: string | null) => void;
  onSendAction: (action: string, payload?: Record<string, unknown>) => Promise<void>;
}

interface SceneHandles {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  orbit: OrbitControls;
  transform: TransformControls;
  proxy: THREE.Object3D;
  meshesGroup: THREE.Group;
  skeletonGroup: THREE.Group;
  comGroup: THREE.Group;
  socketsGroup: THREE.Group;
  frustumGroup: THREE.Group;
  effectorsGroup: THREE.Group;
}

function disposeGroup(group: THREE.Group): void {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      if (obj instanceof THREE.Mesh || obj instanceof THREE.LineSegments || obj instanceof THREE.Line) {
        obj.geometry.dispose();
        const mat = obj.material;
        if (Array.isArray(mat)) {
          mat.forEach((m) => m.dispose());
        } else if (mat) {
          mat.dispose();
        }
      }
    });
  }
}

function buildFrustumSegments(
  posArr: [number, number, number],
  lookArr: [number, number, number],
  fovYDeg: number,
  aspect: number,
  depthScale = 0.42,
): Float32Array {
  const pos = new THREE.Vector3(posArr[0], posArr[1], posArr[2]);
  const look = new THREE.Vector3(lookArr[0], lookArr[1], lookArr[2]);
  const forward = look.clone().sub(pos);
  if (forward.lengthSq() < 1e-10) {
    forward.set(0, 0, -1);
  } else {
    forward.normalize();
  }

  let upWorld = new THREE.Vector3(0, 1, 0);
  if (Math.abs(forward.dot(upWorld)) > 0.999) {
    upWorld = new THREE.Vector3(0, 0, 1);
  }

  const right = new THREE.Vector3().crossVectors(forward, upWorld).normalize();
  const up = new THREE.Vector3().crossVectors(right, forward).normalize();

  const halfH = Math.tan(THREE.MathUtils.degToRad(fovYDeg) * 0.5) * depthScale;
  const halfW = halfH * Math.max(0.1, aspect);

  const center = pos.clone().addScaledVector(forward, depthScale);
  const tl = center.clone().addScaledVector(up, halfH).addScaledVector(right, -halfW);
  const tr = center.clone().addScaledVector(up, halfH).addScaledVector(right, halfW);
  const br = center.clone().addScaledVector(up, -halfH).addScaledVector(right, halfW);
  const bl = center.clone().addScaledVector(up, -halfH).addScaledVector(right, -halfW);

  const pairs = [
    pos, tl, pos, tr, pos, br, pos, bl,
    tl, tr, tr, br, br, bl, bl, tl,
  ];
  const out = new Float32Array(pairs.length * 3);
  pairs.forEach((v, idx) => {
    out[idx * 3] = v.x;
    out[idx * 3 + 1] = v.y;
    out[idx * 3 + 2] = v.z;
  });
  return out;
}

export function ThreeViewportCanvas({
  viewport,
  selectedEffectorKey,
  showMeshes,
  showWireframe,
  showSkeleton,
  showCom,
  showSockets,
  showFrustum,
  snapCameraTrigger,
  onSelectEffector,
  onSendAction,
}: ThreeViewportCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const handlesRef = useRef<SceneHandles | null>(null);
  const isDraggingRef = useRef(false);
  const lastDragSendRef = useRef(0);
  const selectedKeyRef = useRef<string | null>(selectedEffectorKey);
  const onSendActionRef = useRef(onSendAction);
  const onSelectEffectorRef = useRef(onSelectEffector);

  selectedKeyRef.current = selectedEffectorKey;
  onSendActionRef.current = onSendAction;
  onSelectEffectorRef.current = onSelectEffector;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) {
      return;
    }

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0b0d12");

    const grid = new THREE.GridHelper(6, 24, "#3f3f46", "#23262e");
    scene.add(grid);

    const hemi = new THREE.HemisphereLight("#e4f0ff", "#20222b", 1.15);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight("#ffffff", 1.45);
    keyLight.position.set(2.5, 4.0, 3.2);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight("#7dd3fc", 0.65);
    rimLight.position.set(-2.5, 2.2, -2.5);
    scene.add(rimLight);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 50);
    camera.position.set(0, 1.35, 3.1);

    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.enableDamping = true;
    orbit.dampingFactor = 0.08;
    orbit.target.set(0, 0.95, 0);
    orbit.update();

    const transform = new TransformControls(camera, renderer.domElement);
    transform.setMode("translate");
    transform.setSize(0.65);
    const helper = transform.getHelper();
    helper.visible = false;
    scene.add(helper);

    const proxy = new THREE.Object3D();
    scene.add(proxy);

    const meshesGroup = new THREE.Group();
    const skeletonGroup = new THREE.Group();
    const comGroup = new THREE.Group();
    const socketsGroup = new THREE.Group();
    const frustumGroup = new THREE.Group();
    const effectorsGroup = new THREE.Group();
    scene.add(meshesGroup, skeletonGroup, comGroup, socketsGroup, frustumGroup, effectorsGroup);

    const handles: SceneHandles = {
      renderer,
      scene,
      camera,
      orbit,
      transform,
      proxy,
      meshesGroup,
      skeletonGroup,
      comGroup,
      socketsGroup,
      frustumGroup,
      effectorsGroup,
    };
    handlesRef.current = handles;

    const handleDraggingChanged = (event: { value: unknown }) => {
      const dragging = Boolean(event.value);
      orbit.enabled = !dragging;
      isDraggingRef.current = dragging;
      const key = selectedKeyRef.current;
      if (!key) {
        return;
      }
      if (dragging) {
        void onSendActionRef.current("record_undo", {});
      } else {
        const p = proxy.position;
        void onSendActionRef.current("set_effector", {
          key,
          enabled: true,
          target_position: [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))],
          record_undo: false,
        });
      }
    };

    const handleObjectChange = () => {
      if (!isDraggingRef.current) {
        return;
      }
      const key = selectedKeyRef.current;
      if (!key) {
        return;
      }
      const now = performance.now();
      if (now - lastDragSendRef.current < 33) {
        return;
      }
      lastDragSendRef.current = now;
      const p = proxy.position;
      void onSendActionRef.current("set_effector", {
        key,
        enabled: true,
        target_position: [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))],
        record_undo: false,
      });
    };

    transform.addEventListener("dragging-changed", handleDraggingChanged);
    transform.addEventListener("objectChange", handleObjectChange);

    // Detection de clic court pour selectionner un effecteur IK dans la scene 3D
    const raycaster = new THREE.Raycaster();
    const pointerNdc = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const handlePointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };

    const handlePointerUp = (e: PointerEvent) => {
      if (isDraggingRef.current) {
        return;
      }
      const dist = Math.hypot(e.clientX - downX, e.clientY - downY);
      if (dist > 5) {
        return;
      }
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(effectorsGroup.children, false);
      if (hits.length > 0) {
        const effKey = hits[0].object.userData.effectorKey;
        if (typeof effKey === "string") {
          onSelectEffectorRef.current(effKey);
        }
      }
    };

    renderer.domElement.addEventListener("pointerdown", handlePointerDown);
    renderer.domElement.addEventListener("pointerup", handlePointerUp);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, entry.contentRect.width);
        const h = Math.max(1, entry.contentRect.height);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = window.requestAnimationFrame(animate);
      orbit.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      window.cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", handlePointerDown);
      renderer.domElement.removeEventListener("pointerup", handlePointerUp);
      transform.removeEventListener("dragging-changed", handleDraggingChanged);
      transform.removeEventListener("objectChange", handleObjectChange);
      transform.detach();
      transform.dispose();
      orbit.dispose();
      disposeGroup(meshesGroup);
      disposeGroup(skeletonGroup);
      disposeGroup(comGroup);
      disposeGroup(socketsGroup);
      disposeGroup(frustumGroup);
      disposeGroup(effectorsGroup);
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
      handlesRef.current = null;
    };
  }, []);

  // Synchronisation des maillages proceduraux
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.meshesGroup);
    for (const m of viewport.meshes) {
      if (m.vertices.length < 9 || m.faces.length < 3) {
        continue;
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.Float32BufferAttribute(m.vertices, 3));
      geom.setIndex(m.faces);
      geom.computeVertexNormals();

      const color = new THREE.Color(m.color[0] / 255, m.color[1] / 255, m.color[2] / 255);
      const mat = new THREE.MeshStandardMaterial({
        color,
        roughness: 0.62,
        metalness: 0.08,
        wireframe: showWireframe,
      });
      const meshObj = new THREE.Mesh(geom, mat);
      meshObj.name = m.name;
      handles.meshesGroup.add(meshObj);
    }
    handles.meshesGroup.visible = showMeshes;
  }, [viewport?.meshes, showMeshes, showWireframe]);

  // Synchronisation du squelette
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.skeletonGroup);
    if (viewport.skeleton_segments.length >= 6) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(viewport.skeleton_segments, 3),
      );
      const mat = new THREE.LineBasicMaterial({
        color: "#facc15",
        depthTest: false,
        transparent: true,
        opacity: 0.92,
      });
      const lines = new THREE.LineSegments(geom, mat);
      lines.renderOrder = 10;
      handles.skeletonGroup.add(lines);
    }
    handles.skeletonGroup.visible = showSkeleton;
  }, [viewport?.skeleton_segments, showSkeleton]);

  // Synchronisation du centre de masse (CoM) et du polygone de support
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.comGroup);
    const comColor = viewport.is_balanced ? "#22c55e" : "#ef4444";

    const comWorld = new THREE.Mesh(
      new THREE.SphereGeometry(0.045, 16, 12),
      new THREE.MeshBasicMaterial({ color: comColor, depthTest: false }),
    );
    comWorld.position.set(viewport.com_world[0], viewport.com_world[1], viewport.com_world[2]);
    comWorld.renderOrder = 12;
    handles.comGroup.add(comWorld);

    const comFloor = new THREE.Mesh(
      new THREE.SphereGeometry(0.032, 16, 12),
      new THREE.MeshBasicMaterial({ color: comColor }),
    );
    comFloor.position.set(viewport.com_floor[0], viewport.com_floor[1], viewport.com_floor[2]);
    handles.comGroup.add(comFloor);

    const dropGeom = new THREE.BufferGeometry();
    dropGeom.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [
          viewport.com_world[0],
          viewport.com_world[1],
          viewport.com_world[2],
          viewport.com_floor[0],
          viewport.com_floor[1],
          viewport.com_floor[2],
        ],
        3,
      ),
    );
    handles.comGroup.add(
      new THREE.LineSegments(dropGeom, new THREE.LineBasicMaterial({ color: comColor })),
    );

    if (viewport.support_segments.length >= 6) {
      const suppGeom = new THREE.BufferGeometry();
      suppGeom.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(viewport.support_segments, 3),
      );
      handles.comGroup.add(
        new THREE.LineSegments(suppGeom, new THREE.LineBasicMaterial({ color: "#22c55e" })),
      );
    }
    handles.comGroup.visible = showCom;
  }, [viewport?.com_world, viewport?.com_floor, viewport?.is_balanced, viewport?.support_segments, showCom]);

  // Synchronisation des sockets d'attachement
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.socketsGroup);
    for (const sock of viewport.sockets) {
      const axes = new THREE.AxesHelper(0.1);
      axes.position.set(sock.position[0], sock.position[1], sock.position[2]);
      axes.quaternion.set(
        sock.rotation_xyzw[0],
        sock.rotation_xyzw[1],
        sock.rotation_xyzw[2],
        sock.rotation_xyzw[3],
      );
      handles.socketsGroup.add(axes);
    }
    handles.socketsGroup.visible = showSockets;
  }, [viewport?.sockets, showSockets]);

  // Synchronisation du frustum camera Ren'Py
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.frustumGroup);
    const segs = buildFrustumSegments(
      viewport.camera.position,
      viewport.camera.look_at,
      viewport.camera.fov_y_deg,
      viewport.camera.aspect,
      0.42,
    );
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
    handles.frustumGroup.add(
      new THREE.LineSegments(geom, new THREE.LineBasicMaterial({ color: "#38bdf8" })),
    );
    handles.frustumGroup.visible = showFrustum;
  }, [viewport?.camera, showFrustum]);

  // Synchronisation des spheres d'effecteurs et du gizmo TransformControls
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport) {
      return;
    }
    disposeGroup(handles.effectorsGroup);

    let selectedEff = null;
    for (const eff of viewport.effectors) {
      const isSelected = eff.key === selectedEffectorKey;
      if (isSelected) {
        selectedEff = eff;
      }
      const sphereColor = isSelected ? "#f59e0b" : eff.enabled ? "#38bdf8" : "#71717a";
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(isSelected ? 0.042 : eff.enabled ? 0.034 : 0.026, 16, 12),
        new THREE.MeshBasicMaterial({
          color: sphereColor,
          transparent: true,
          opacity: isSelected ? 0.95 : eff.enabled ? 0.85 : 0.45,
          depthTest: false,
        }),
      );
      sphere.position.set(eff.target_position[0], eff.target_position[1], eff.target_position[2]);
      sphere.renderOrder = 15;
      sphere.userData.effectorKey = eff.key;
      handles.effectorsGroup.add(sphere);
    }

    const helper = handles.transform.getHelper();
    if (selectedEff) {
      if (!isDraggingRef.current) {
        handles.proxy.position.set(
          selectedEff.target_position[0],
          selectedEff.target_position[1],
          selectedEff.target_position[2],
        );
      }
      if (handles.transform.object !== handles.proxy) {
        handles.transform.attach(handles.proxy);
      }
      handles.transform.enabled = true;
      helper.visible = true;
    } else {
      handles.transform.detach();
      handles.transform.enabled = false;
      helper.visible = false;
    }
  }, [viewport?.effectors, selectedEffectorKey]);

  // Recentrage camera sur la vue Ren'Py
  useEffect(() => {
    const handles = handlesRef.current;
    if (!handles || !viewport || snapCameraTrigger === 0) {
      return;
    }
    handles.camera.position.set(
      viewport.camera.position[0],
      viewport.camera.position[1],
      viewport.camera.position[2],
    );
    handles.orbit.target.set(
      viewport.camera.look_at[0],
      viewport.camera.look_at[1],
      viewport.camera.look_at[2],
    );
    handles.orbit.update();
  }, [snapCameraTrigger]);

  return <div ref={containerRef} className="h-full w-full cursor-grab active:cursor-grabbing" />;
}
