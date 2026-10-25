import { useEffect, useMemo } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js'
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js'
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js'
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js'
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js'

/** Generate → Source: the callus in 3D, rendered the way the rendering lab chose (web/lab3d.html, variant 4).
 *  - every cell at full slicing detail, packed as delivered (one merged mesh from web/scripts/export_assets.py)
 *  - cut open by the cut plane; the cut face shows the real section (cells filled, walls as light lines), the same
 *    cut the 2D cell map shows — live from /api/slice, or one of the 30 saved cuts with the server off
 *  - ambient occlusion (three.js GTAO) for depth, thin light lines where two cells meet (cell-id pass)
 *  Rendering is taken over from R3F (useFrame priority 1) so the passes run in order: tissue → AO → cell borders →
 *  cap → tone mapping. The cap is drawn last without a depth test: it faces the camera and nothing kept by the cut
 *  lies in front of it. */
export type Cap = { src: string; corners: Record<'tl' | 'tr' | 'bl' | 'br', number[]> }

export function Tissue3D({ url, normal, offset, cap }: { url: string; normal: number[]; offset: number; cap: Cap | null }) {
  const { gl, scene, camera, size } = useThree()
  const { scene: model } = useGLTF(url)
  const n = useMemo(() => new THREE.Vector3(...normal).normalize(), [normal[0], normal[1], normal[2]])     // eslint-disable-line react-hooks/exhaustive-deps
  const plane = useMemo(() => new THREE.Plane(), [])
  plane.set(n.clone().negate(), offset)                         // keeps the side below the cut

  // cell material: flat colour per cell (vertex colours from the export), back faces seen through the cut drawn unlit
  const meshes = useMemo(() => {
    const out: THREE.Mesh[] = []
    const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62, metalness: 0, side: THREE.DoubleSide })
    mat.onBeforeCompile = (s) => {
      s.fragmentShader = s.fragmentShader.replace('#include <opaque_fragment>',
        '#include <opaque_fragment>\nif (!gl_FrontFacing) gl_FragColor = vec4(vColor.rgb * 0.82, 1.0);')
    }
    model.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh) { m.material = mat; out.push(m) } })
    return out
  }, [model])

  useEffect(() => {
    gl.clippingPlanes = [plane]
    gl.toneMappingExposure = 1.05
    return () => { gl.clippingPlanes = [] }
  }, [gl, plane])                                                // background stays transparent: the page shows through

  const fx = useMemo(() => {
    const idMaterial = new THREE.ShaderMaterial({
      clipping: true, side: THREE.DoubleSide,
      vertexShader: `attribute float _cid; varying float vId;
        #include <clipping_planes_pars_vertex>
        void main() { vId = _cid; vec4 mvPosition = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mvPosition;
        #include <clipping_planes_vertex>
        }`,
      fragmentShader: `varying float vId;
        #include <clipping_planes_pars_fragment>
        void main() {
        #include <clipping_planes_fragment>
        float id = floor(vId + 0.5); gl_FragColor = vec4(mod(id, 256.0) / 255.0, floor(id / 256.0) / 255.0, 1.0, 1.0); }`,
    })
    const idTarget = new THREE.WebGLRenderTarget(1, 1, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter })
    const edges = new ShaderPass({
      uniforms: { tDiffuse: { value: null }, tId: { value: null }, px: { value: new THREE.Vector2() },
        line: { value: new THREE.Color('#eef5f1') }, strength: { value: 0.72 } },
      vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: `uniform sampler2D tDiffuse; uniform sampler2D tId; uniform vec2 px; uniform vec3 line; uniform float strength; varying vec2 vUv;
        void main() {
          vec4 c = texture2D(tDiffuse, vUv);
          vec3 a = texture2D(tId, vUv).rgb; float k = 0.0;          // share of the 8 neighbours in another cell
          for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) {
            if (i == 0 && j == 0) continue;
            vec3 o = texture2D(tId, vUv + vec2(float(i), float(j)) * px).rgb;
            if ((a.b > 0.5 || o.b > 0.5) && distance(a, o) > 0.001) k += 1.0;
          }
          gl_FragColor = vec4(mix(c.rgb, line, strength * smoothstep(0.0, 4.0, k)), c.a);
        }`,
    })
    edges.uniforms.tId.value = idTarget.texture                // ShaderPass clones uniforms and drops render-target textures
    const capScene = new THREE.Scene()
    const capMesh = new THREE.Mesh(new THREE.BufferGeometry(),
      new THREE.MeshBasicMaterial({ transparent: true, alphaTest: 0.5, side: THREE.DoubleSide, depthTest: false }))
    capScene.add(capMesh)
    const composer = new EffectComposer(gl, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }))
    composer.addPass(new RenderPass(scene, camera))
    const gtao = new GTAOPass(scene, camera, 1, 1)
    gtao.updateGtaoMaterial({ radius: 9, distanceExponent: 1.6, thickness: 4, scale: 1.25, samples: 16 })
    gtao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, rings: 2, samples: 16 })
    composer.addPass(gtao)
    composer.addPass(edges)
    const capPass = new RenderPass(capScene, camera)
    capPass.clear = false
    capPass.clearDepth = true
    composer.addPass(capPass)
    composer.addPass(new OutputPass())
    return { idMaterial, idTarget, edges, capMesh, composer }
  }, [gl, scene, camera])

  useEffect(() => {
    const pr = gl.getPixelRatio()
    fx.composer.setPixelRatio(pr)
    fx.composer.setSize(size.width, size.height)
    fx.idTarget.setSize(size.width * pr, size.height * pr)
    fx.edges.uniforms.px.value.set(1 / (size.width * pr), 1 / (size.height * pr))
  }, [fx, gl, size.width, size.height])

  // the cap follows the cut: its image and where that image sits on the plane
  useEffect(() => {
    const m = fx.capMesh
    const mat = m.material as THREE.MeshBasicMaterial
    if (!cap) { m.visible = false; return }
    let alive = true
    new THREE.TextureLoader().loadAsync(cap.src).then((tex) => {
      if (!alive) return tex.dispose()
      tex.colorSpace = THREE.SRGBColorSpace
      tex.anisotropy = 8
      const lift = n.clone().multiplyScalar(-0.05)
      const P = (k: keyof Cap['corners']) => new THREE.Vector3(...cap.corners[k]).add(lift)
      const g = new THREE.BufferGeometry().setFromPoints([P('tl'), P('tr'), P('bl'), P('br')])
      g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0], 2))
      g.setIndex([0, 2, 1, 2, 3, 1])
      m.geometry.dispose(); m.geometry = g
      mat.map?.dispose(); mat.map = tex; mat.needsUpdate = true
      m.visible = true
    })
    return () => { alive = false }
  }, [fx, cap?.src, n]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => () => { fx.composer.dispose(); fx.idTarget.dispose() }, [fx])

  useFrame(() => {
    scene.overrideMaterial = fx.idMaterial
    gl.setRenderTarget(fx.idTarget); gl.setClearColor(0x000000, 0); gl.clear(); gl.render(scene, camera)
    scene.overrideMaterial = null; gl.setRenderTarget(null)
    fx.composer.render()
  }, 1)

  return <>
    <hemisphereLight args={['#ffffff', '#24302c', 0.75]} />
    <directionalLight position={[260, -120, 600]} intensity={2.1} />
    <directionalLight position={[-400, 300, -100]} intensity={0.45} color="#cfe6ff" />
    {meshes.length > 0 && <primitive object={model} />}
  </>
}
